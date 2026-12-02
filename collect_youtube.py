"""Collect public YouTube video text, comments and replies for screening.

Three ways to choose videos (use one per run):
  --queries   FILE  keyword search (one query per line)
  --channels  FILE  every video a channel uploaded inside the date window
                    (one channel per line: @handle, channel URL or UC... ID)
  --videos    FILE  specific videos you found by hand (one URL or ID per line)

Output rows follow data/raw_records.csv, plus screening-aid columns
(record_type, zu_hint_score, also_found_in_sessions, parent_record_id).
Nothing collected here is labelled, verified or screened: every row still
goes through the screening, evidence and annotation steps in the guides.

Author names, channel IDs of commenters and profile data are NOT stored
(POPIA data minimisation). Only the public text, its URL, its date and the
video title (as context) are kept.

Examples (VS Code terminal; the API key is read from the .env file):
  .\\.venv\\Scripts\\python.exe collect_youtube.py --channels data/youtube_channels.txt `
      --keywords data/election_keywords.txt --published-after 2024-02-01 --published-before 2024-06-30 `
      --output data/raw/yt_batch01.csv --log data/raw/yt_log_batch01.csv --collector NM --include-replies
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = 'https://www.googleapis.com/youtube/v3/'

RAW_FIELDS = ['record_id', 'source_id', 'session_id', 'original_post_url', 'posted_at', 'collected_at',
              'original_text', 'context_notes', 'translation_notes', 'language', 'claim_group_id', 'collector_id',
              'record_type', 'parent_record_id', 'zu_hint_score', 'also_found_in_sessions']
LOG_FIELDS = ['session_id', 'source_id', 'platform', 'exact_query', 'date_from', 'date_to', 'searched_at',
              'result_order', 'inspection_limit', 'inspected_count', 'captured_count', 'limitations', 'collector_id']

# Common isiZulu function words and election terms. This is a SCREENING AID to
# sort candidates for human review. It is not language identification and must
# never replace the annotator's language decision.
ZU_MARKERS = {
    'ukuthi', 'futhi', 'kodwa', 'ngoba', 'uma', 'lapho', 'kanye', 'akukho', 'abantu', 'lokho', 'kakhulu',
    'manje', 'ukhetho', 'ukuvota', 'amavoti', 'ivoti', 'ukubhalisa', 'iqembu', 'uhulumeni', 'izwe', 'sizovota',
    'bavote', 'vota', 'khetha', 'yini', 'kuze', 'nje', 'wonke', 'bonke', 'thina', 'nina', 'bona', 'mina',
}


def load_env_file(path='.env'):
    """Read KEY=VALUE lines from a .env file in the current folder (VS Code style).
    Values already set in the environment win. Lines starting with # are ignored.
    Keeps API keys out of commands and out of the guides."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and not os.environ.get(k):
            os.environ[k] = v


def now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def zu_hint(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0
    return round(sum(w in ZU_MARKERS for w in words) / len(words), 3)


def stable_id(kind, native_id):
    """Short, stable, non-reversible ID so the same item always gets the same record_id."""
    return 'YT' + kind[0].upper() + hashlib.sha256(native_id.encode()).hexdigest()[:12].upper()


def read_list(path):
    return [x.strip() for x in Path(path).read_text(encoding='utf-8').splitlines()
            if x.strip() and not x.strip().startswith('#')]


def video_id(s):
    """Accept a bare ID or any common YouTube URL form."""
    s = s.strip()
    m = re.search(r'(?:v=|youtu\.be/|/shorts/|/live/|/embed/)([A-Za-z0-9_-]{11})', s)
    if m:
        return m.group(1)
    if re.fullmatch(r'[A-Za-z0-9_-]{11}', s):
        return s
    raise ValueError(f'Not a YouTube video URL or ID: {s}')


class YouTube:
    def __init__(self, key, pause=0.2, opener=urllib.request.urlopen):
        self.key, self.pause, self.opener = key, pause, opener
        self.calls = {}

    def get(self, endpoint, **params):
        params = {k: v for k, v in params.items() if v not in (None, '')}
        params['key'] = self.key
        url = API + endpoint + '?' + urllib.parse.urlencode(params)
        for attempt in range(4):
            try:
                with self.opener(url, timeout=30) as r:
                    self.calls[endpoint] = self.calls.get(endpoint, 0) + 1
                    time.sleep(self.pause)
                    return json.loads(r.read().decode('utf-8'))
            except urllib.error.HTTPError as e:
                body = e.read().decode('utf-8', 'replace')
                reason = ''
                try:
                    reason = json.loads(body)['error']['errors'][0]['reason']
                except Exception:
                    pass
                if reason in ('commentsDisabled', 'videoNotFound', 'forbidden', 'channelNotFound', 'playlistNotFound'):
                    return {'_skipped': reason}
                if reason in ('quotaExceeded', 'dailyLimitExceeded', 'rateLimitExceeded') or e.code == 403:
                    raise RuntimeError(f'YouTube quota/permission stop ({reason or e.code}). Save progress; resume tomorrow.')
                if e.code >= 500 and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f'YouTube API error {e.code}: {body[:300]}')
        raise RuntimeError('YouTube API kept failing after retries.')


def rfc3339(day, end=False):
    return f'{day}T23:59:59Z' if end else f'{day}T00:00:00Z'


def in_window(ts, date_from, date_to):
    return bool(ts) and rfc3339(date_from) <= ts <= rfc3339(date_to, True)


def matches(text, keywords):
    if not keywords:
        return True
    t = text.lower()
    return any(k.lower() in t for k in keywords)


# ---------------------------------------------------------------- video finders
def videos_by_search(yt, query, date_from, date_to, max_videos, region='ZA', lang='zu'):
    videos, token = [], None
    while len(videos) < max_videos:
        res = yt.get('search', part='snippet', q=query, type='video', order='relevance',
                     publishedAfter=rfc3339(date_from), publishedBefore=rfc3339(date_to, True),
                     regionCode=region, relevanceLanguage=lang, maxResults=min(50, max_videos - len(videos)),
                     pageToken=token)
        for it in res.get('items', []):
            sn = it['snippet']
            videos.append({'id': it['id']['videoId'], 'title': sn.get('title', ''), 'description': sn.get('description', ''),
                           'publishedAt': sn.get('publishedAt', '')})
        token = res.get('nextPageToken')
        if not token:
            break
    return videos[:max_videos], ['regionCode=ZA and relevanceLanguage=zu are ranking hints, not filters']


def resolve_channel(yt, spec):
    spec = spec.strip()
    m = re.search(r'(UC[A-Za-z0-9_-]{22})', spec)
    if m:
        res = yt.get('channels', part='snippet,contentDetails', id=m.group(1))
    else:
        handle = re.search(r'@([A-Za-z0-9._-]+)', spec)
        handle = handle.group(1) if handle else spec.lstrip('@')
        res = yt.get('channels', part='snippet,contentDetails', forHandle='@' + handle)
    items = res.get('items', [])
    if not items:
        return None
    ch = items[0]
    return {'id': ch['id'], 'title': ch['snippet'].get('title', ''),
            'uploads': ch['contentDetails']['relatedPlaylists']['uploads']}


def videos_by_channel(yt, spec, date_from, date_to, max_videos, keywords):
    ch = resolve_channel(yt, spec)
    if not ch:
        return [], [f'channel not found: {spec}'], spec
    videos, token, scanned, stop = [], None, 0, False
    while not stop and len(videos) < max_videos:
        res = yt.get('playlistItems', part='snippet,contentDetails', playlistId=ch['uploads'], maxResults=50, pageToken=token)
        if '_skipped' in res:
            return [], [f'uploads playlist unavailable: {res["_skipped"]}'], ch['title']
        for it in res.get('items', []):
            scanned += 1
            published = it['contentDetails'].get('videoPublishedAt') or it['snippet'].get('publishedAt', '')
            if published and published < rfc3339(date_from):
                stop = True  # uploads are newest first; everything after this is older
                break
            if not in_window(published, date_from, date_to):
                continue
            sn = it['snippet']
            text = sn.get('title', '') + '\n' + sn.get('description', '')
            if not matches(text, keywords):
                continue
            videos.append({'id': it['contentDetails']['videoId'], 'title': sn.get('title', ''),
                           'description': sn.get('description', ''), 'publishedAt': published})
            if len(videos) >= max_videos:
                break
        token = res.get('nextPageToken')
        if not token:
            break
    notes = [f'channel "{ch["title"]}": scanned {scanned} uploads']
    if keywords:
        notes.append('title/description keyword filter applied')
    return videos, notes, ch['title']


def videos_by_ids(yt, ids):
    videos, notes = [], []
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        res = yt.get('videos', part='snippet', id=','.join(chunk))
        found = {it['id']: it for it in res.get('items', [])}
        for vid in chunk:
            if vid not in found:
                notes.append(f'{vid}:unavailable')
                continue
            sn = found[vid]['snippet']
            videos.append({'id': vid, 'title': sn.get('title', ''), 'description': sn.get('description', ''),
                           'publishedAt': sn.get('publishedAt', '')})
    return videos, notes


# ---------------------------------------------------------------- harvesting
class Harvest:
    def __init__(self, yt, collector, date_from, date_to, max_comments, include_replies, max_replies, comment_window):
        self.yt, self.collector = yt, collector
        self.date_from, self.date_to = date_from, date_to
        self.max_comments, self.include_replies, self.max_replies = max_comments, include_replies, max_replies
        self.comment_window = comment_window
        self.records, self.logs = {}, []

    def add(self, session, kind, native_id, url, posted, text, context, parent=''):
        text = (text or '').strip()
        if not text:
            return 0
        if kind != 'video' and self.comment_window and not in_window(posted, self.date_from, self.date_to):
            return 0
        rid = stable_id(kind, native_id)
        if rid in self.records:
            seen = self.records[rid]['also_found_in_sessions']
            if session != self.records[rid]['session_id'] and session not in seen.split('|'):
                self.records[rid]['also_found_in_sessions'] = (seen + '|' + session).strip('|')
            return 0
        self.records[rid] = {
            'record_id': rid, 'source_id': 'SRC_YOUTUBE', 'session_id': session, 'original_post_url': url,
            'posted_at': posted, 'collected_at': now_iso(), 'original_text': text, 'context_notes': context,
            'translation_notes': '', 'language': '', 'claim_group_id': '', 'collector_id': self.collector,
            'record_type': kind, 'parent_record_id': parent, 'zu_hint_score': zu_hint(text), 'also_found_in_sessions': ''}
        return 1

    def replies(self, session, vid, parent_id, parent_rid, title):
        got, token, captured = 0, None, 0
        while got < self.max_replies:
            res = self.yt.get('comments', part='snippet', parentId=parent_id, textFormat='plainText',
                              maxResults=min(100, self.max_replies - got), pageToken=token)
            if '_skipped' in res:
                break
            for c in res.get('items', []):
                s = c['snippet']
                got += 1
                captured += self.add(session, 'reply', c['id'], f'https://www.youtube.com/watch?v={vid}&lc={c["id"]}',
                                     s.get('publishedAt', ''), s.get('textOriginal') or s.get('textDisplay', ''),
                                     f'Reply on video: {title}', parent_rid)
            token = res.get('nextPageToken')
            if not token:
                break
        return got, captured

    def video(self, session, v, limitations):
        vid, title = v['id'], v['title']
        inspected = 1
        captured = self.add(session, 'video', vid, f'https://www.youtube.com/watch?v={vid}', v['publishedAt'],
                            (title + '\n' + v.get('description', '')).strip(), 'Video title and description')
        got, token = 0, None
        while got < self.max_comments:
            res = self.yt.get('commentThreads', part='snippet', videoId=vid, textFormat='plainText',
                              order='relevance', maxResults=min(100, self.max_comments - got), pageToken=token)
            if '_skipped' in res:
                limitations.append(f'{vid}:{res["_skipped"]}')
                break
            for item in res.get('items', []):
                top = item['snippet']['topLevelComment']
                s = top['snippet']
                inspected += 1
                got += 1
                crid = stable_id('comment', top['id'])
                captured += self.add(session, 'comment', top['id'], f'https://www.youtube.com/watch?v={vid}&lc={top["id"]}',
                                     s.get('publishedAt', ''), s.get('textOriginal') or s.get('textDisplay', ''),
                                     f'Comment on video: {title}')
                if self.include_replies and item['snippet'].get('totalReplyCount', 0) > 0:
                    n, c = self.replies(session, vid, top['id'], crid, title)
                    inspected += n
                    captured += c
            token = res.get('nextPageToken')
            if not token:
                break
        return inspected, captured

    def session(self, session, label, videos, notes, mode, limit_text):
        searched_at = now_iso()
        inspected = captured = 0
        limitations = list(notes)
        for v in videos:
            i, c = self.video(session, v, limitations)
            inspected += i
            captured += c
        self.logs.append({'session_id': session, 'source_id': 'SRC_YOUTUBE', 'platform': 'YouTube',
                          'exact_query': f'{mode}: {label}', 'date_from': self.date_from, 'date_to': self.date_to,
                          'searched_at': searched_at, 'result_order': 'relevance (comments)' if mode != 'search' else 'relevance (search and comments)',
                          'inspection_limit': limit_text, 'inspected_count': inspected, 'captured_count': captured,
                          'limitations': '; '.join(limitations[:25]), 'collector_id': self.collector})
        print(f'  {label}: {len(videos)} videos, {captured} new records', flush=True)


def run(yt, mode, items, date_from, date_to, max_videos, max_comments, collector, keywords=None,
        include_replies=False, max_replies=20, comment_window=False):
    h = Harvest(yt, collector, date_from, date_to, max_comments, include_replies, max_replies, comment_window)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d%H%M')
    limit = f'{max_videos} videos x {max_comments} comments' + (f' (+ up to {max_replies} replies each)' if include_replies else '')
    if mode == 'videos':
        ids = []
        for s in items:
            vid = video_id(s)
            if vid not in ids:
                ids.append(vid)
        videos, notes = videos_by_ids(yt, ids)
        h.session(f'YT{stamp}_V01', f'{len(ids)} listed videos', videos, notes, 'videos', f'listed videos x {max_comments} comments')
    else:
        for i, item in enumerate(items, 1):
            session = f'YT{stamp}_{"S" if mode == "search" else "C"}{i:03d}'
            before = set(h.records)
            try:
                if mode == 'search':
                    videos, notes = videos_by_search(yt, item, date_from, date_to, max_videos)
                    label = item
                else:
                    videos, notes, label = videos_by_channel(yt, item, date_from, date_to, max_videos, keywords)
                print(f'[{i}/{len(items)}]', end='', flush=True)
                h.session(session, label, videos, notes, mode, limit)
            except RuntimeError as e:
                if i == 1:
                    raise
                # Keep only the queries/channels that finished, so every saved record has a log row.
                for rid in set(h.records) - before:
                    del h.records[rid]
                print('', flush=True)
                return list(h.records.values()), h.logs, {'reason': str(e), 'done': i - 1, 'remaining': items[i - 1:]}
    return list(h.records.values()), h.logs, None


def write_csv(path, fields, rows):
    path = Path(path)
    if path.exists():
        raise ValueError(f'{path} already exists. Use a new batch filename so earlier batches are preserved.')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    load_env_file()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--queries', help='File: one search query per line')
    src.add_argument('--channels', help='File: one channel per line (@handle, URL or UC... ID)')
    src.add_argument('--videos', help='File: one video URL or ID per line')
    p.add_argument('--keywords', help='Channel mode only: keep videos whose title/description contains any of these words (file, one per line)')
    p.add_argument('--published-after', required=True, help='YYYY-MM-DD (inclusive)')
    p.add_argument('--published-before', required=True, help='YYYY-MM-DD (inclusive)')
    p.add_argument('--max-videos', type=int, default=25, help='Per query or channel (default 25)')
    p.add_argument('--max-comments', type=int, default=100, help='Top-level comments per video (default 100)')
    p.add_argument('--include-replies', action='store_true', help='Also collect replies to comments')
    p.add_argument('--max-replies', type=int, default=20, help='Replies per comment when --include-replies (default 20)')
    p.add_argument('--comments-in-window', action='store_true',
                   help='Keep only comments/replies posted inside the date window (recommended for older videos)')
    p.add_argument('--output', required=True)
    p.add_argument('--log', required=True)
    p.add_argument('--collector', required=True, help='Your collector ID, e.g. NM')
    p.add_argument('--api-key', default=os.environ.get('YT_API_KEY'), help='Or set the YT_API_KEY environment variable')
    a = p.parse_args(argv)
    if not a.api_key:
        sys.exit('ERROR: no YouTube API key. Put YT_API_KEY=your-key in the .env file in the pack folder (see .env.example), or pass --api-key.')
    for d in (a.published_after, a.published_before):
        datetime.strptime(d, '%Y-%m-%d')
    for f in (a.output, a.log):
        if Path(f).exists():
            sys.exit(f'ERROR: {f} already exists. Use a new batch filename.')
    mode, path = ('search', a.queries) if a.queries else ('channels', a.channels) if a.channels else ('videos', a.videos)
    items = read_list(path)
    if not items:
        sys.exit(f'ERROR: no entries found in {path}.')
    keywords = read_list(a.keywords) if a.keywords else None
    if keywords and mode != 'channels':
        sys.exit('ERROR: --keywords only applies with --channels.')
    yt = YouTube(a.api_key)
    try:
        records, logs, stopped = run(yt, mode, items, a.published_after, a.published_before, a.max_videos, a.max_comments,
                                     a.collector, keywords, a.include_replies, a.max_replies, a.comments_in_window)
    except (RuntimeError, ValueError) as e:
        sys.exit(f'ERROR: {e} Nothing was saved from this run.')
    write_csv(a.output, RAW_FIELDS, records)
    write_csv(a.log, LOG_FIELDS, logs)
    kinds = {}
    for r in records:
        kinds[r['record_type']] = kinds.get(r['record_type'], 0) + 1
    if stopped:
        rest = Path(a.output).with_name(Path(a.output).stem + '_remaining.txt')
        rest.write_text('\n'.join(stopped['remaining']) + '\n', encoding='utf-8')
        print(f'STOPPED EARLY: {stopped["reason"]}')
        print(f'Saved {len(records)} records {kinds} from the {stopped["done"]} of {len(items)} lines that finished -> {a.output}')
        print(f'The {len(stopped["remaining"])} lines not collected are listed in {rest}. '
              f'Tomorrow, run them with --{"queries" if mode == "search" else "channels"} {rest.as_posix()} and a NEW batch name. API calls: {yt.calls}')
        return
    print(f'Done: {len(records)} unique records {kinds} -> {a.output}. API calls: {yt.calls}')


if __name__ == '__main__':
    main()
