import asyncio
import re
import time
import weakref

from ai import AiRoute, AiTarget
from system.load_save import load_data, save_data
from trans.trans_ai_utils import glossary_text, extract_glossary

API = ''
API_KEYS = []
API_INDEX = 0

AI_TARGET = AiRoute.DEFAULT_TARGET
MODEL_NAME = AiRoute.DEFAULT_MODEL
CUSTOM_AI_PROMPT = ''
MAX_RETRIES = 3
MAX_SPLIT_DEPTH = 4
ONE_MAX = False

USE_ADVANCED_CENSOR = False
CENSOR_SHUFFLE = True
CENSOR_EXTRACT_MODE = "word"
CENSOR_PAPAGO = False

IMG_TAG_PATTERN = re.compile(r'-img-:[^\s\r\n]+')

_LOOP_LOCKS = weakref.WeakKeyDictionary()
_cooldown_until = 0.0
_switches_in_cycle = 0
_last_switch_time = 0.0

KEYLESS_TARGETS = (int(AiTarget.OLLAMA), int(AiTarget.PLAYGROUND))

_TARGET_POOLS = {}
_TARGET_SWITCH = {}

ai_route = AiRoute(ai_target=AI_TARGET, api=API)


class ForceStopException(Exception):
    pass


def _uses_own_pool(target) -> bool:
    if target is None:
        return False
    target = int(target)
    return target != int(AiRoute.DEFAULT_TARGET) and target not in KEYLESS_TARGETS


def _target_switch_state(target: int) -> dict:
    return _TARGET_SWITCH.setdefault(
        int(target), {"cooldown_until": 0.0, "switches": 0, "last_switch": 0.0}
    )


def _reset_switch_state(target=None):
    global _cooldown_until, _switches_in_cycle, _last_switch_time
    if _uses_own_pool(target):
        _TARGET_SWITCH.pop(int(target), None)
        return
    _cooldown_until = 0.0
    _switches_in_cycle = 0
    _last_switch_time = 0.0


def set_cooldown(seconds: float, target=None):
    global _cooldown_until
    until = time.time() + float(seconds)
    if _uses_own_pool(target):
        state = _target_switch_state(target)
        state["cooldown_until"] = max(state["cooldown_until"], until)
        return
    _cooldown_until = max(_cooldown_until, until)


def get_cooldown_remaining(target=None) -> float:
    if _uses_own_pool(target):
        return max(0.0, _target_switch_state(target)["cooldown_until"] - time.time())
    return max(0.0, _cooldown_until - time.time())


async def wait_cooldown(target=None):
    while True:
        rem = get_cooldown_remaining(target)
        if rem <= 0:
            break
        await asyncio.sleep(min(rem, 0.5))


def _normalize_pool(raw_keys, single, raw_index):
    if isinstance(raw_keys, list):
        keys = [str(k).strip() for k in raw_keys if str(k).strip()]
    else:
        keys = []

    single = str(single or '').strip()
    if not keys and single:
        keys = [single]

    try:
        index = int(raw_index)
    except (ValueError, TypeError):
        index = 0
    if not keys or index < 0 or index >= len(keys):
        index = 0
    return keys, index


def load_target_pools(data=None):
    if data is None:
        data = load_data()
    pools = {}
    for target in AiRoute.TARGET_NAMES.keys():
        if not _uses_own_pool(target):
            continue
        single_k, list_k, idx_k = AiRoute.get_storage_keys(target)
        keys, index = _normalize_pool(data.get(list_k), data.get(single_k), data.get(idx_k))
        pools[int(target)] = {"keys": keys, "index": index}
    _TARGET_POOLS.clear()
    _TARGET_POOLS.update(pools)


def _get_target_pool(target: int) -> dict:
    target = int(target)
    if target not in _TARGET_POOLS:
        load_target_pools()
    return _TARGET_POOLS.setdefault(target, {"keys": [], "index": 0})


def get_active_key(target=None) -> str:
    if not _uses_own_pool(target):
        return API
    pool = _get_target_pool(target)
    keys = pool["keys"]
    return keys[pool["index"]] if keys else ''


def get_target_keys(target=None) -> list:
    if not _uses_own_pool(target):
        return list(API_KEYS)
    return list(_get_target_pool(target)["keys"])


def _get_switch_lock():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.Lock()

    if loop not in _LOOP_LOCKS:
        _LOOP_LOCKS[loop] = asyncio.Lock()
    return _LOOP_LOCKS[loop]


def get_client(api_key: str = None):
    return ai_route.get_raw_client(api_key)


def refresh_client(api_key: str = None):
    return ai_route.refresh_client(api_key)


class _ClientProxy:
    def __getattr__(self, name):
        return getattr(get_client(), name)


client = _ClientProxy()
glossary_text.client = client


def set_ai_target(target: int):
    global AI_TARGET
    AI_TARGET = target
    ai_route.set_target(target)


def set_api_key(api_key):
    global API, API_KEYS, API_INDEX
    API = api_key.strip() or ''
    ai_route.set_api(API)
    if API:
        if not API_KEYS:
            API_KEYS = [API]
            API_INDEX = 0
        elif 0 <= API_INDEX < len(API_KEYS):
            API_KEYS[API_INDEX] = API
        else:
            API_KEYS.append(API)
            API_INDEX = len(API_KEYS) - 1
    _reset_switch_state()
    data = load_data()
    data['api'] = API
    data['api_keys'] = API_KEYS
    data['api_index'] = API_INDEX
    save_data(data)


def set_api_keys(keys, active_index=0):
    global API, API_KEYS, API_INDEX
    API_KEYS = [str(k).strip() for k in keys if str(k).strip()]
    if not API_KEYS:
        API_INDEX = 0
        API = ''
    else:
        API_INDEX = max(0, min(int(active_index), len(API_KEYS) - 1))
        API = API_KEYS[API_INDEX]
    ai_route.set_api(API)
    _reset_switch_state()
    data = load_data()
    data['api'] = API
    data['api_keys'] = API_KEYS
    data['api_index'] = API_INDEX
    save_data(data)


def set_api_index(index):
    global API, API_KEYS, API_INDEX
    if not API_KEYS:
        return False
    API_INDEX = max(0, min(int(index), len(API_KEYS) - 1))
    API = API_KEYS[API_INDEX]
    ai_route.set_api(API)
    _reset_switch_state()
    data = load_data()
    data['api'] = API
    data['api_keys'] = API_KEYS
    data['api_index'] = API_INDEX
    save_data(data)
    return True


async def _switch_target_key_safe(target: int, failed_key: str, wait_seconds: float = 0):
    target = int(target)
    lock = _get_switch_lock()
    async with lock:
        pool = _get_target_pool(target)
        keys = pool["keys"]
        unique_keys = set(keys)
        if len(unique_keys) <= 1:
            return False, pool["index"], False, False

        if get_cooldown_remaining(target) > 0:
            return True, pool["index"], False, True

        if keys[pool["index"]] != failed_key:
            return True, pool["index"], False, False

        state = _target_switch_state(target)
        now = time.time()
        cooldown_sec = float(wait_seconds) if wait_seconds and float(wait_seconds) > 0 else 5.0
        if state["last_switch"] > 0 and (now - state["last_switch"]) > max(cooldown_sec, 60.0):
            state["switches"] = 0
        state["last_switch"] = now

        next_index = pool["index"]
        for _ in range(len(keys)):
            next_index = (next_index + 1) % len(keys)
            if keys[next_index] != failed_key:
                break

        state["switches"] += 1
        wrapped = state["switches"] >= len(unique_keys)
        if wrapped:
            state["switches"] = 0
            set_cooldown(cooldown_sec, target)

        pool["index"] = next_index
        single_k, list_k, idx_k = AiRoute.get_storage_keys(target)
        data = load_data()
        data[single_k] = keys[next_index]
        data[list_k] = keys
        data[idx_k] = next_index
        save_data(data)

        return True, next_index, True, wrapped


async def switch_api_key_safe(failed_key: str, wait_seconds: float = 0, log_callback=None, ai_target=None):
    global API, API_KEYS, API_INDEX, _switches_in_cycle, _last_switch_time
    if _uses_own_pool(ai_target):
        return await _switch_target_key_safe(ai_target, failed_key, wait_seconds)

    lock = _get_switch_lock()
    async with lock:
        unique_keys = set(API_KEYS)
        if len(unique_keys) <= 1:
            return False, API_INDEX, False, False

        if get_cooldown_remaining() > 0:
            return True, API_INDEX, False, True

        if API == failed_key:
            now = time.time()
            cooldown_sec = float(wait_seconds) if wait_seconds and float(wait_seconds) > 0 else 5.0
            if _last_switch_time > 0 and (now - _last_switch_time) > max(cooldown_sec, 60.0):
                _switches_in_cycle = 0
            _last_switch_time = now

            next_index = API_INDEX
            for _ in range(len(API_KEYS)):
                next_index = (next_index + 1) % len(API_KEYS)
                if API_KEYS[next_index] != failed_key:
                    break

            _switches_in_cycle += 1
            wrapped = _switches_in_cycle >= len(unique_keys)
            if wrapped:
                _switches_in_cycle = 0
                set_cooldown(cooldown_sec)

            API_INDEX = next_index
            API = API_KEYS[API_INDEX]
            ai_route.set_api(API)
            data = load_data()
            data['api'] = API
            data['api_keys'] = API_KEYS
            data['api_index'] = API_INDEX
            save_data(data)

            return True, API_INDEX, True, wrapped
        else:
            return True, API_INDEX, False, False


def switch_to_next_api_key():
    global API, API_KEYS, API_INDEX
    if len(API_KEYS) <= 1:
        return False
    API_INDEX = (API_INDEX + 1) % len(API_KEYS)
    API = API_KEYS[API_INDEX]
    ai_route.set_api(API)
    _reset_switch_state()
    data = load_data()
    data['api'] = API
    data['api_keys'] = API_KEYS
    data['api_index'] = API_INDEX
    save_data(data)
    return True


def rest():
    global API, API_KEYS, API_INDEX, MAX_RETRIES, MAX_SPLIT_DEPTH, ONE_MAX
    data = load_data()
    try:
        MAX_RETRIES = max(1, min(20, int(data.get('MAX_RETRIES', 3))))
    except (ValueError, TypeError):
        MAX_RETRIES = 3
    try:
        MAX_SPLIT_DEPTH = max(0, min(8, int(data.get('MAX_SPLIT_DEPTH', 4))))
    except (ValueError, TypeError):
        MAX_SPLIT_DEPTH = 4
    ONE_MAX = bool(data.get('ONE_MAX', False))
    API_KEYS, API_INDEX = _normalize_pool(data.get('api_keys', []), data.get('api', ''), data.get('api_index', 0))
    API = API_KEYS[API_INDEX] if API_KEYS else ''

    ai_route.set_api(API)
    _reset_switch_state()
    _TARGET_SWITCH.clear()
    load_target_pools(data)


rest()