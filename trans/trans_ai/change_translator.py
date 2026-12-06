import asyncio
import json
import os
import re
from trans.trans_ai_utils import (
    detect_raw_text,
    save_translation_json,
    save_translation_txt
)
import down.down as down
from .json_translator import _parse_json_title_metadata
from .config import ForceStopException
from .chunk_utils import _is_stopped


def _safe_name(text):
    return re.sub(r'[\\/:*?"<>|]', '_', str(text)).strip()


def find_json_backup_dir(json_path, data=None):
    if data is None:
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            return None
    if not isinstance(data, dict):
        return None

    names = []
    recorded = data.get('backup_dir')
    if isinstance(recorded, str) and recorded.strip():
        names.append(os.path.basename(os.path.normpath(recorded.strip())))

    title = data.get('name')
    chunk = data.get('chunk')
    if title and chunk is not None:
        names.append(f"ai_down_{_safe_name(title)}_{chunk}")
        if os.path.basename(json_path).endswith('_복원.json'):
            restored_book_title = _parse_json_title_metadata(title)[0]
            names.append(f"ai_down_{_safe_name(restored_book_title)}_{chunk}")

    search_dirs = [os.path.dirname(os.path.abspath(json_path))]
    trs_dir = os.path.abspath(os.path.join(down.downin.base_data.OUTFOLDER, "trs"))
    if os.path.normcase(trs_dir) != os.path.normcase(search_dirs[0]):
        search_dirs.append(trs_dir)

    for base in search_dirs:
        for name in names:
            candidate = os.path.join(base, name)
            if os.path.isdir(candidate):
                return candidate
    return None


def _find_backup_dir(file_path: str, chunk=None):
    out = down.downin.base_data.OUTFOLDER + '/'
    trs_dir = os.path.join(out, "trs")

    if os.path.isdir(file_path):
        base = os.path.basename(os.path.normpath(file_path))
        if base.startswith("ai_down_"):
            return os.path.abspath(file_path)

    parent = os.path.dirname(os.path.abspath(file_path))
    if os.path.basename(parent).startswith("ai_down_"):
        return parent

    if os.path.isfile(file_path) and file_path.lower().endswith('.json'):
        return find_json_backup_dir(file_path)

    safe_candidate = None
    chunk_candidate = str(chunk) if chunk is not None else None

    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]

    if not safe_candidate:
        m_save = re.match(r'^save_(.+?)(?:\s*_\s*|_복원|_)?(\d+)?(?:_복원)?$', name_no_ext)
        if m_save:
            safe_candidate = m_save.group(1).strip()
            if not chunk_candidate and m_save.group(2):
                chunk_candidate = m_save.group(2)
        else:
            clean = re.sub(r'(_번역|_복원|\(raw\))+$', '', name_no_ext).strip()
            safe_candidate = re.sub(r'[\\/:*?"<>|]', '_', clean).strip()

    if os.path.exists(trs_dir):
        if safe_candidate and chunk_candidate:
            exact_dir = os.path.join(trs_dir, f"ai_down_{safe_candidate}_{chunk_candidate}")
            if os.path.isdir(exact_dir):
                return exact_dir

        if safe_candidate:
            prefix = f"ai_down_{safe_candidate}_"
            for d in os.listdir(trs_dir):
                full_d = os.path.join(trs_dir, d)
                if os.path.isdir(full_d) and (d == f"ai_down_{safe_candidate}" or d.startswith(prefix)):
                    return full_d

            core_name = safe_candidate.replace('_복원', '').replace('_번역', '').strip('_')
            for d in os.listdir(trs_dir):
                full_d = os.path.join(trs_dir, d)
                if os.path.isdir(full_d) and d.startswith("ai_down_") and core_name in d:
                    return full_d

    return None


def Change_file(
    file_path: str,
    chunk=None,
    check=None,
    check_i=None
) -> str:
    try:
        if _is_stopped(check, check_i):
            return ''

        if not file_path:
            return ''

        title = None
        raw = False
        json_path = None
        saved_data = None

        if os.path.isfile(file_path) and file_path.lower().endswith('.json'):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    j_data = json.load(f)
                if isinstance(j_data, dict):
                    title = j_data.get('name')
                    raw = bool(j_data.get('raw', False))
                    json_path = file_path
                    saved_data = j_data
            except Exception:
                pass

        backup_dir = _find_backup_dir(file_path, chunk)
        if backup_dir and not os.path.isdir(backup_dir):
            backup_dir = None
        if not backup_dir and saved_data is None:
            return ''

        # 백업 파일 '{n}.txt'는 JSON의 n-1번 청크다(파일 번호는 1부터, JSON 키는 0부터).
        backup_chunks = {}
        if backup_dir:
            for fname in os.listdir(backup_dir):
                m = re.match(r'^(\d+)\.txt$', fname)
                if not m or int(m.group(1)) < 1:
                    continue
                if _is_stopped(check, check_i):
                    return ''
                try:
                    with open(os.path.join(backup_dir, fname), 'r', encoding='utf-8') as f:
                        backup_chunks[int(m.group(1)) - 1] = f.read()
                except Exception:
                    pass

        if backup_dir:
            dir_name = os.path.basename(os.path.normpath(backup_dir))
            m_dir = re.match(r'^ai_down_(.+)_(\d+)$', dir_name)
            if m_dir:
                safe = m_dir.group(1)
                chunk_val = int(m_dir.group(2))
            else:
                safe = dir_name.replace('ai_down_', '')
                chunk_val = chunk if chunk is not None else 5000
        else:
            safe = ''
            chunk_val = saved_data.get('chunk', chunk if chunk is not None else 5000)

        if saved_data is None:
            if not backup_chunks:
                return ''
            trs_dir = os.path.dirname(os.path.normpath(backup_dir))
            possible_jsons = [
                os.path.join(trs_dir, f"save_{safe} _ {chunk_val}.json"),
                os.path.join(trs_dir, f"save_{safe}_{chunk_val}_복원.json"),
                os.path.join(trs_dir, f"save_{safe}_{chunk_val}.json")
            ]
            for pj in possible_jsons:
                if os.path.exists(pj):
                    try:
                        with open(pj, 'r', encoding='utf-8') as f:
                            j_data = json.load(f)
                        if not isinstance(j_data, dict):
                            continue
                        title = j_data.get('name')
                        raw = bool(j_data.get('raw', False))
                        json_path = pj
                        saved_data = j_data
                        break
                    except Exception:
                        pass

        if not title:
            title = safe or 'restored'

        if saved_data is not None and backup_chunks:
            json_chunks = {int(k) for k in saved_data if k.isdigit()}
            json_chunks |= {int(k[:-2]) for k in saved_data if k.endswith('-j') and k[:-2].isdigit()}
            if json_chunks:
                backup_chunks = {i: t for i, t in backup_chunks.items() if i in json_chunks}

        translations = {}
        if saved_data is not None:
            for k, v in saved_data.items():
                if k.isdigit() and isinstance(v, str):
                    translations[int(k)] = v
        translations.update(backup_chunks)
        parts = [translations[i] for i in sorted(translations)]
        if not parts:
            return ''
        final_result = '\n\n'.join(p for p in parts if p)

        if not raw:
            raw = detect_raw_text(final_result)

        restored_book_title, author, episode, restored_name = _parse_json_title_metadata(title)
        clean_book_title = re.sub(r'(_번역|_복원)+$', '', restored_book_title).strip()
        # JSON 재번역 결과(_복원.json)는 처음 만들 때처럼 '_복원'이 붙은 제목으로 EPUB을 만든다.
        # 떼어 내면 원래 작품의 EPUB과 파일 이름이 같아져 그 파일을 덮어쓴다.
        is_restored = bool(json_path) and os.path.basename(json_path).endswith('_복원.json')
        book_title = restored_book_title if is_restored else clean_book_title

        if _is_stopped(check, check_i):
            return ''

        if raw:
            raw_header = [book_title, author, '(raw)']
            if episode:
                raw_header.append(episode)
            epub_text = '\n'.join(raw_header) + f'\n+---+\n{final_result}'
        else:
            normal_header = [f'{book_title}_번역']
            if author:
                normal_header.append(author)
            if episode:
                normal_header.append(episode)
            epub_text = '\n'.join(normal_header) + f'\n+---+\n{final_result}'

        epub_ok = down.create_epub_from_merged_txt(txt_value=epub_text, RAW=raw)
        if not epub_ok:
            return ''

        if _is_stopped(check, check_i):
            return ''

        out = down.downin.base_data.OUTFOLDER + '/'
        safe_title = _safe_name(book_title)
        if raw:
            os.makedirs(os.path.join(out, "epub", "raw_txt"), exist_ok=True)
            txt_path = os.path.join(out, "epub", "raw_txt", f"{safe_title}.txt")
            r_title = f'''{book_title}
{author}
(raw)
{'+---+\n'}{book_title} | {author}

'''
            if not _is_stopped(check, check_i):
                save_translation_txt(parts, r_title, txt_path)

        if saved_data is not None:
            record_dir = bool(backup_dir) and not saved_data.get('backup_dir')
            if backup_chunks or record_dir:
                for idx, text in backup_chunks.items():
                    saved_data[str(idx)] = text
                if record_dir:
                    saved_data['backup_dir'] = os.path.basename(os.path.normpath(backup_dir))
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(saved_data, f, ensure_ascii=False, indent=4)
        else:
            if not json_path:
                json_path = os.path.join(out, "trs", f"save_{safe_title}_{chunk_val}_복원.json")
            translated = [backup_chunks.get(i) for i in range(max(backup_chunks) + 1)]
            save_translation_json(translated, None, chunk_val, restored_name, json_path, raw=raw, backup_dir=backup_dir)

        return json_path

    except (ForceStopException, asyncio.CancelledError):
        return ''
    except Exception as e:
        return ''