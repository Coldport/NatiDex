import json
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import requests
from html.parser import HTMLParser
from pyinaturalist import get_observation_species_counts, get_observations


class _TextExtractor(HTMLParser):
    """Strips HTML tags, skips script/style/sup content, collects visible text."""
    def __init__(self):
        super().__init__()
        self._parts = []
        self._skip  = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "sup"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "sup"):
            self._skip = False

    def handle_data(self, data):
        if not self._skip:
            self._parts.append(data)

    def get_text(self):
        return " ".join(self._parts)


def _extract_facts(text: str, title: str = "") -> dict:
    """Parse safety flags, size, and mass from plain Wikipedia intro text."""
    t = text.lower()
    n = title.lower()   # species/common name used for name-based hints

    # ── Venomous ──────────────────────────────────────────────────────
    # Text patterns: direct mentions of venom delivery
    venomous = bool(re.search(
        r'\bvenomous\b|\benvenomat\w+|\bvenom\b'
        r'|\bpit viper\b|\bviper\b|\badder\b|\bcobra\b|\bmamba\b'
        r'|\brattlesnake\b|\bkrait\b|\bboomslang\b|\bcopperhead\b'
        r'|\bfangs?\b|\bsting\b|\bstings\b|\bstinger\b'
        r'|\bnematocyst\b|\bspinnerets\b|\bparalyses? (?:its )?prey\b',
        t
    ))
    # Name-based: common names AND Latin genera for venomous insects/animals
    venomous = venomous or bool(re.search(
        # Common name hints
        r'\bbee\b|\bwasp\b|\bhornet\b|\bscorpion\b|\byellow.?jacket\b'
        r'|\bfire ant\b|\bjellyfish\b|\bsea anemone\b'
        # Latin genera: bees, wasps, hornets, ants
        r'|\bbombus\b|\bapis\b|\bvespula\b|\bvespa\b|\bpolistes\b'
        r'|\bsolenopsis\b|\bponera\b',
        n
    ))
    if re.search(r'\bnon.?venomous\b|\bnot venomous\b|\blacks? venom\b', t):
        venomous = False

    # ── Poisonous ─────────────────────────────────────────────────────
    poisonous = bool(re.search(
        r'\bpoisonous\b|\btoxic\b|\btoxin\b|\bpoison\b'
        r'|\bneurotoxin\b|\bhemotoxin\b|\bcardiotoxin\b|\btetrodotoxin\b'
        r'|\bpoisoning\b|\bintoxicat\w+\b'
        r'|\bunpalatable\b|\bdistasteful to\b'
        r'|\bdeter(?:s|red)? predators\b|\bchemical defen\w+\b',
        t
    ))
    if re.search(r'\bnot (?:poisonous|toxic)\b|\bnon.?(?:poisonous|toxic)\b', t):
        poisonous = False

    # ── Dangerous ─────────────────────────────────────────────────────
    dangerous = bool(re.search(
        r'\bdangerous\b|\bdeadly\b|\bfatal\b|\blethal\b'
        r'|\battacks?\s+humans?\b|\battacks?\s+people\b|\battacks?\s+livestock\b'
        r'|\bman.eating\b|\bman.?killer\b|\bhuman fatalities?\b'
        r'|\bkills?\s+humans?\b|\bkills?\s+people\b'
        r'|\bapex predator\b|\btop predator\b|\blarge predator\b'
        r'|\bknown to (?:attack|kill|bite)\b'
        r'|\bcan (?:kill|be fatal|be lethal)\b'
        r'|\bposes? a (?:danger|threat|risk) to humans?\b'
        r'|\bresponsible for (?:deaths?|fatalities?)\b'
        r'|\bferocious\b|\baggressive (?:toward|towards|to) humans?\b'
        # Taxonomic group mentions that imply a predatory mammal
        r'|\bspecies of canine\b|\bspecies of (?:bear|wolf|fox)\b'
        r'|\blarge (?:cat|feline|felid)\b|\bbig cat\b'
        r'|\bspecies of (?:crocodil|alligator)\b',
        t
    ))
    # Name-based: well-known dangerous animals whose Wikipedia intros
    # often avoid explicit "dangerous" language
    dangerous = dangerous or bool(re.search(
        r'\bcoyote\b|\bwolf\b|\bwolves\b|\bwolverine\b'
        r'|\blion\b|\btiger\b|\bleopard\b|\bjaguar\b'
        r'|\bcougar\b|\bpuma\b|\bmountain lion\b|\bcheetah\b|\blynx\b|\bbobcat\b'
        r'|\bgrizzly\b|\bpolar bear\b|\bbrown bear\b|\bblack bear\b|\bbear\b'
        r'|\bcrocodile\b|\bcrocodilian\b|\balligator\b|\bkomodo dragon\b'
        r'|\bgreat white\b|\bbull shark\b|\btiger shark\b|\bhammerhead\b'
        r'|\bmoose\b|\bwild boar\b|\bboar\b|\bcassowary\b'
        r'|\bhippopotamus\b|\bhippo\b|\bgila monster\b',
        n   # checked against title + species name
    ))

    def _find(keywords, units):
        kw = '|'.join(keywords)
        u  = '|'.join(units)
        # range: "grow to 10–35 cm"
        m = re.search(rf'(?:{kw}).{{0,25}}?(\d+(?:[.,]\d+)?)\s*(?:to|–|-)\s*(\d+(?:[.,]\d+)?)\s*({u})', t)
        if m:
            return f"{m.group(1)}\u2013{m.group(2)} {m.group(3)}"
        # single: "up to 30 cm"
        m = re.search(rf'(?:{kw}).{{0,20}}?(\d+(?:[.,]\d+)?)\s*({u})', t)
        return f"{m.group(1)} {m.group(2)}" if m else None

    size = _find(
        [r"reach", r"grow", r"length", r"long\b", r"height", r"tall\b", r"wingspan", r"up to"],
        [r"mm", r"cm", r"m\b", r"in\b", r"inch", r"feet", r"ft\b"],
    )
    mass = _find(
        [r"weigh", r"weight", r"mass"],
        [r"kg\b", r"g\b", r"lb\b", r"lbs\b", r"pound", r"oz\b"],
    )
    speed = _find(
        [r"speed", r"speeds?", r"run(?:ning)?\b", r"swim(?:ming)?\b", r"fly(?:ing)?\b",
         r"travel(?:ling)?\b", r"reach(?:ing)?\b", r"capable of", r"up to"],
        [r"km/h", r"mph", r"m/s", r"kph", r"knots?"],
    )
    lifespan = _find(
        [r"lifespan", r"life\s*span", r"live(?:s)?\b", r"live(?:s)? (?:up to|for|about)",
         r"longevity", r"maximum age", r"lives? to"],
        [r"years?", r"months?"],
    )

    # ── Habitat / Location ─────────────────────────────────────────────
    habitat = None
    _hab_m = re.search(
        r'(?:found in|native to|endemic to|inhabits?\b|lives? in|occurs? in'
        r'|distributed (?:across|throughout|in)|ranges? (?:from|across|throughout|over)'
        r'|common(?:ly)? (?:found|seen) in|widespread (?:across|throughout|in))'
        r'[^.;]{0,120}',
        t
    )
    if _hab_m:
        phrase = _hab_m.group(0).strip()
        # Trim at the first conjunction to keep it brief
        for _sep in [', and ', ' and ', ', but ', '; ']:
            _idx = phrase.find(_sep, 20)
            if _idx != -1:
                phrase = phrase[:_idx]
        habitat = phrase[:90].strip().rstrip(',').strip()

    # ── Carnivore ─────────────────────────────────────────────────────
    carnivore = bool(re.search(
        r'\bcarnivore\b|\bcarnivorous\b'
        r'|\binsectivore\b|\binsectivorous\b'
        r'|\bpiscivore\b|\bpiscivorous\b'
        r'|\bpreys? on\b'
        r'|\bfeeds? (?:mainly |primarily |largely |exclusively )?on '
            r'(?:insects?|mammals?|birds?|fish|prey|worms?|invertebrates?|flesh|meat|rodents?)\b'
        r'|\beats? (?:mainly |primarily |largely )?'
            r'(?:insects?|mammals?|birds?|fish|prey|worms?|invertebrates?|flesh|meat|rodents?)\b'
        r'|\bdiet (?:consist|compris|made up).{0,25}'
            r'(?:insects?|mammals?|birds?|fish|meat|prey|flesh|worms?|invertebrates?)\b'
        r'|\bprimarily carnivorous\b|\bmainly carnivorous\b|\blargely carnivorous\b',
        t
    ))

    # ── Predator ──────────────────────────────────────────────────────
    predator = bool(re.search(
        r'\bpredatory\b|\bactive predator\b|\bambush predator\b'
        r'|\bapex predator\b|\btop predator\b|\blarge predator\b'
        r'|\bsit.and.wait predator\b|\bgeneralist predator\b|\bspecialist predator\b'
        r'|\bactive hunter\b|\bhunts? in packs?\b|\bhunts? cooperatively\b'
        r'|\bstalks? (?:its )?prey\b|\blies? in wait\b'
        r'|\bpursues? prey\b|\bchases? (?:its )?prey\b'
        r'|\bis an? (?:\w+ )?predator\b',
        t
    ))

    return {"venomous": venomous, "poisonous": poisonous, "dangerous": dangerous,
            "carnivore": carnivore, "predator": predator,
            "size": size, "mass": mass,
            "speed": speed, "lifespan": lifespan, "habitat": habitat}


def _fetch_wiki(name: str, wiki_dir: str, force: bool = False) -> None:
    """Fetch Wikipedia article + thumbnail for a species; save to wiki_dir.

    name  – underscore form, e.g. 'Homo_sapiens'
    force – if True, overwrite existing json (used by refresh)
    Files written:
      wiki/{name}.json    – title, description, extract_html, has_image, facts
      wiki/img/{name}.jpg – thumbnail (if available)
    Skipped if json already exists and force is False.
    """
    img_dir   = os.path.join(wiki_dir, "img")
    json_file = os.path.join(wiki_dir, f"{name}.json")
    img_file  = os.path.join(img_dir,  f"{name}.jpg")

    if os.path.exists(json_file) and not force:
        return

    os.makedirs(img_dir, exist_ok=True)

    latin = name.replace("_", " ")
    data = None
    for attempt in range(3):
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action":      "query",
                    "titles":      latin,
                    "prop":        "extracts|pageimages",
                    "exintro":     "1",
                    "piprop":      "thumbnail",
                    "pithumbsize": "500",
                    "format":      "json",
                    "redirects":   "1",
                },
                timeout=5,
                headers={"User-Agent": "NatiDex/1.0 (species identifier)"},
            )
        except Exception as e:
            print(f"[wiki] {name} attempt {attempt+1} failed: {e}")
            if attempt < 2:
                time.sleep(10 * (attempt + 1))  # 10s, 20s
            continue
        if resp.status_code == 429:
            wait = min(int(resp.headers.get("Retry-After", 5)), 20)
            print(f"[wiki] {name} rate-limited — waiting {wait}s")
            time.sleep(wait)
            continue
        if not resp.ok:
            print(f"[wiki] {name} attempt {attempt+1} failed: HTTP {resp.status_code}")
            if attempt < 2:
                time.sleep(10 * (attempt + 1))
            continue
        data = resp.json()
        break
    if data is None:
        return

    pages = data.get("query", {}).get("pages", {})
    if not pages:
        return
    page = next(iter(pages.values()))
    if "missing" in page:
        return

    extract_html = page.get("extract", "")
    thumb_url    = (page.get("thumbnail") or {}).get("source", "")
    has_image    = bool(thumb_url) and not os.path.exists(img_file)

    parser = _TextExtractor()
    parser.feed(extract_html)
    plain = parser.get_text()

    first_sentence = (plain.split(".")[0] + ".").strip() if plain else ""

    payload = {
        "title":        page.get("title", latin),
        "description":  first_sentence,
        "extract_html": extract_html,
        "has_image":    has_image or os.path.exists(img_file),
        "facts":        _extract_facts(plain, title=f"{page.get('title', latin)} {name}"),
    }

    if has_image:
        try:
            img_bytes = requests.get(thumb_url, timeout=8,
                                     headers={"User-Agent": "NatiDex/1.0"}).content
            with open(img_file, "wb") as f:
                f.write(img_bytes)
        except Exception:
            payload["has_image"] = False

    try:
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except OSError:
        pass


_STATE_FILE = "download_state.json"


def _state_path(data_dir):
    """Resume state lives with its dataset, so each directory resumes on its own.

    The default "data" directory keeps using the original file in the project root.
    """
    if os.path.abspath(data_dir) == os.path.abspath("data"):
        return _STATE_FILE
    return os.path.join(data_dir, _STATE_FILE)


class DownloadController:
    def __init__(self):
        self._stop = threading.Event()
        self._running = False

    def is_running(self):
        return self._running

    def stop(self):
        self._stop.set()

    def start(self, on_update, animal_limit=1250, plant_limit=1250, photos_per_species=50, data_dir="data",
              photo_delay=0.0):
        self._running = True
        self._stop.clear()
        try:
            _download(on_update, self._stop, animal_limit, plant_limit, photos_per_species, data_dir,
                      photo_delay)
        except Exception as e:
            import traceback
            traceback.print_exc()
            on_update({"type": "download_status", "status": "error", "message": str(e)})
        finally:
            self._running = False


def _load_state(state_file, animal_limit, plant_limit, photos_per_species):
    """Load saved download state if it exists and matches current params."""
    if not os.path.exists(state_file):
        return None
    try:
        with open(state_file, encoding="utf-8") as f:
            state = json.load(f)
        if (state.get("animal_limit") == animal_limit and
                state.get("plant_limit") == plant_limit and
                state.get("photos_per_species") == photos_per_species):
            return state
    except Exception:
        pass
    return None


def _save_state(state_file, state):
    try:
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
    except Exception:
        pass


# ── Photo downloads ──────────────────────────────────────────────────
# iNaturalist asks for less than 5 GB of photos an hour and 24 GB a day, and may block
# anyone over that for good. Stay a little under both, however many run at once.
_PARALLEL       = 8
_BYTES_PER_HOUR = 4.5e9
_BYTES_PER_DAY  = 22e9
_USAGE_FILE     = "download_usage.json"   # survives restarts, so the daily total stays right


class _Pacer:
    """Spaces out photo downloads to respect the limits and the chosen pause."""

    def __init__(self, stop_event, gap=0.0, on_wait=None):
        self._stop, self._gap, self._on_wait = stop_event, gap, on_wait
        self._lock = threading.Lock()
        self._next = 0.0
        self._size = 110e3                # average photo; updated as they arrive
        self._hours = {}
        try:
            with open(_USAGE_FILE, encoding="utf-8") as f:
                self._hours = {int(k): float(v) for k, v in json.load(f).items()}
        except (OSError, ValueError, AttributeError):
            pass

    def _today(self):
        now = int(time.time() // 3600)
        self._hours = {h: b for h, b in self._hours.items() if h > now - 24}
        return sum(self._hours.values())

    def wait_turn(self):
        """Block until the next photo may start. False if the download was stopped."""
        told = False
        while not self._stop.is_set():
            with self._lock:
                if self._today() < _BYTES_PER_DAY:
                    now = time.monotonic()
                    start = max(now, self._next)
                    self._next = start + max(self._gap, self._size / (_BYTES_PER_HOUR / 3600))
                    break
            if not told and self._on_wait:
                self._on_wait()
                told = True
            self._stop.wait(60)
        else:
            return False
        return not self._stop.wait(max(0.0, start - time.monotonic()))

    def used(self, size):
        with self._lock:
            hour = int(time.time() // 3600)
            self._hours[hour] = self._hours.get(hour, 0) + size
            self._size += (size - self._size) * 0.02

    def back_off(self, seconds):
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)

    def save(self):
        with self._lock:
            self._today()
            try:
                with open(_USAGE_FILE, "w", encoding="utf-8") as f:
                    json.dump(self._hours, f)
            except OSError:
                pass


def _count_photos(folder):
    try:
        return sum(1 for f in os.listdir(folder) if f.endswith(".jpg") and not f.startswith("._"))
    except OSError:
        return 0


def _fetch_photo(session, pacer, url, path):
    """Download one photo. True if it was saved."""
    if not pacer.wait_turn():
        return False
    try:
        r = session.get(url, timeout=15)
        pacer.used(len(r.content))
        if r.status_code in (429, 503):
            try:
                pause = min(float(r.headers.get("Retry-After", 30)), 300)
            except ValueError:
                pause = 30
            pacer.back_off(pause)
            return False
        # Error pages used to be saved as if they were photos
        if not r.ok or r.content[:2] != b"\xff\xd8" and not r.headers.get("Content-Type", "").startswith("image/"):
            return False
        with open(path + ".part", "wb") as f:
            f.write(r.content)
        os.replace(path + ".part", path)  # a stopped download never leaves half a photo
        return True
    except (requests.RequestException, OSError):
        return False


def _photo_pages(taxon_id):
    """Every (photo id, url) for a species, asking for more pages only when needed."""
    page, size = 1, 200  # API maximum per page
    while True:
        results = get_observations(taxon_id=taxon_id, photos=True, quality_grade='research',
                                   per_page=size, page=page).get('results', [])
        for res in results:
            for photo in res.get('photos', []):
                yield photo['id'], photo['url'].replace('square', 'medium')
        if len(results) < size:
            return
        page += 1


def _download(on_update, stop_event, animal_limit, plant_limit, photos_per_species, data_dir,
              photo_delay=0.0):
    os.makedirs(data_dir, exist_ok=True)
    state_file = _state_path(data_dir)

    # Build list of (taxon_id, limit) pairs for requested kingdoms
    kingdoms = []
    if animal_limit > 0:
        kingdoms.append({"id": 1,     "limit": animal_limit, "name": "Animals"})
    if plant_limit > 0:
        kingdoms.append({"id": 47126, "limit": plant_limit,  "name": "Plants"})

    # ── Step 1: Load saved state OR fetch species from API ───────────
    state = _load_state(state_file, animal_limit, plant_limit, photos_per_species)

    if state is not None:
        all_species   = state["species"]
        resume_from   = state.get("last_completed_idx", -1) + 1
        on_update({
            "type":         "download_status",
            "status":       "resuming",
            "from_species": resume_from,
            "total_species": len(all_species),
        })
        print(f"[NatiDex] Resuming download from species #{resume_from} "
              f"(of {len(all_species)})")
    else:
        # Fresh start — fetch all species metadata from iNaturalist
        API_MAX = 500
        all_species = []
        for k in kingdoms:
            if stop_event.is_set():
                break
            on_update({"type": "download_status", "status": "fetching_species",
                       "kingdom_id": k["id"]})
            page = 1
            k_fetched = 0
            while k_fetched < k["limit"]:
                need = k["limit"] - k_fetched
                counts = get_observation_species_counts(
                    taxon_id=k["id"], quality_grade='research',
                    per_page=min(API_MAX, need), page=page
                )
                results = counts.get('results', [])
                if not results:
                    break
                for record in results:
                    taxon = record['taxon']
                    all_species.append({
                        "name":         taxon['name'].replace(" ", "_"),
                        "display_name": taxon['name'],
                        "id":           taxon['id'],
                        "common_name":  taxon.get('preferred_common_name', ''),
                        "kingdom":      k["name"],
                    })
                    k_fetched += 1
                if len(results) < min(API_MAX, need):
                    break
                page += 1

        resume_from = 0
        # Persist species list immediately so future restarts can skip this step
        _save_state(state_file, {
            "animal_limit":        animal_limit,
            "plant_limit":         plant_limit,
            "photos_per_species":  photos_per_species,
            "species":             all_species,
            "last_completed_idx":  -1,
        })

    total_species = len(all_species)
    total_target  = total_species * photos_per_species

    # Always refresh common names mapping (cheap, instant)
    # Merge new common names into existing file so trained-model lookups still work
    try:
        with open("common_names.json", encoding="utf-8") as f:
            common_names = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        common_names = {}
    common_names.update({s["name"]: s["common_name"] for s in all_species if s["common_name"]})
    with open("common_names.json", "w", encoding="utf-8") as f:
        json.dump(common_names, f, ensure_ascii=False)

    on_update({
        "type":              "download_init",
        "total_species":     total_species,
        "species":           [s["display_name"] for s in all_species],
        "photos_per_species": photos_per_species,
        "resuming_from":     resume_from,
    })

    # ── Compute overall_downloaded count for already-finished species ─
    overall_downloaded = 0
    for i in range(resume_from):
        sp = all_species[i]
        sp_path = os.path.join(data_dir, sp["name"])
        existing = _count_photos(sp_path)
        overall_downloaded += min(existing, photos_per_species)

    def fetch_article(name):
        if not stop_event.is_set() and not os.path.exists(os.path.join("wiki", f"{name}.json")):
            _fetch_wiki(name, "wiki")
            stop_event.wait(1.5)  # Wikipedia rate-limits aggressive clients

    seen    = set()
    pacer   = _Pacer(stop_event, photo_delay, lambda: on_update(
        {"type": "download_status", "status": "daily_limit"}))
    session = requests.Session()  # keeps connections open between photos
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=_PARALLEL))
    pool     = ThreadPoolExecutor(_PARALLEL, thread_name_prefix="photo")
    articles = ThreadPoolExecutor(1, thread_name_prefix="article")
    try:
        # ── Step 2: Download photos per species ─────────────────────────
        for idx, species in enumerate(all_species):
            if stop_event.is_set():
                break

            # Skip already-completed species without touching the filesystem beyond
            # a quick listdir — this is now only the pre-resume entries.
            if idx < resume_from:
                continue

            name         = species["name"]
            display_name = species["display_name"]
            taxon_id     = species["id"]
            save_path    = os.path.join(data_dir, name)

            existing = _count_photos(save_path)

            # Fetch Wikipedia data (skipped if file already exists)
            # in the background: one at a time with a polite delay, without holding up photos
            articles.submit(fetch_article, name)

            # Skip species that already have enough photos
            if existing >= photos_per_species:
                overall_downloaded += photos_per_species
                on_update({
                    "type":               "download_species_done",
                    "species":            display_name,
                    "species_idx":        idx,
                    "downloaded":         photos_per_species,
                    "total":              photos_per_species,
                    "skipped":            True,
                    "overall_pct":        round(overall_downloaded / max(total_target, 1) * 100, 1),
                    "overall_downloaded": overall_downloaded,
                    "overall_total":      total_target,
                })
                _save_state(state_file, {
                    "animal_limit":       animal_limit,
                    "plant_limit":        plant_limit,
                    "photos_per_species": photos_per_species,
                    "species":            all_species,
                    "last_completed_idx": idx,
                })
                continue

            os.makedirs(save_path, exist_ok=True)
            on_update({
                "type":          "download_species_start",
                "species":       display_name,
                "species_idx":   idx,
                "total_species": total_species,
            })

            downloaded = existing
            photos_left = _photo_pages(taxon_id)
            jobs = set()
            while not stop_event.is_set():
                # Never start more than are still needed, so no species goes over its number
                while photos_left and len(jobs) < _PARALLEL and downloaded + len(jobs) < photos_per_species:
                    photo = next(photos_left, None)
                    if photo is None:
                        photos_left = None  # no more photos exist for this species
                        break
                    photo_path = os.path.join(save_path, f"{photo[0]}.jpg")
                    if photo[0] in seen or os.path.exists(photo_path):
                        continue  # already counted in `existing`, or already on its way
                    seen.add(photo[0])
                    jobs.add(pool.submit(_fetch_photo, session, pacer, photo[1], photo_path))
                if not jobs:
                    break
                finished, jobs = wait(jobs, return_when=FIRST_COMPLETED)
                for job in finished:
                    if not job.result():
                        continue
                    downloaded         += 1
                    overall_downloaded += 1
                    on_update({
                        "type":               "download_progress",
                        "species":            display_name,
                        "species_idx":        idx,
                        "downloaded":         downloaded,
                        "total":              photos_per_species,
                        "species_pct":        round(downloaded / photos_per_species * 100, 1),
                        "overall_pct":        round(overall_downloaded / max(total_target, 1) * 100, 1),
                        "overall_downloaded": overall_downloaded,
                        "overall_total":      total_target,
                    })
            downloaded += sum(job.result() for job in jobs)  # let the last few finish after a stop
            pacer.save()

            # Stopped part-way: don't record this species as complete, so that a
            # resume comes back and finishes it.
            if stop_event.is_set() and downloaded < photos_per_species:
                break

            on_update({
                "type":               "download_species_done",
                "species":            display_name,
                "species_idx":        idx,
                "downloaded":         downloaded,
                "total":              photos_per_species,
                "skipped":            False,
                "overall_pct":        round(overall_downloaded / max(total_target, 1) * 100, 1),
                "overall_downloaded": overall_downloaded,
                "overall_total":      total_target,
            })

            # Checkpoint progress so a restart can skip this species
            _save_state(state_file, {
                "animal_limit":       animal_limit,
                "plant_limit":        plant_limit,
                "photos_per_species": photos_per_species,
                "species":            all_species,
                "last_completed_idx": idx,
            })
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        articles.shutdown(wait=True, cancel_futures=stop_event.is_set())
        pacer.save()
        session.close()

    if stop_event.is_set():
        on_update({"type": "download_status", "status": "stopped"})
    else:
        # Clean up state file — download is complete
        try:
            os.remove(state_file)
        except OSError:
            pass
        on_update({"type": "download_status", "status": "done"})
