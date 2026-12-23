# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Solipsist Studios Inc. (https://solipsist.studio)

"""mux_sogst_audio.py - add, replace or remove the soundtrack of a .sogst.

The sound is an audio file that is already encoded (docs/sogst-format.md
section 4.9) and already lined up: its time 0 is the start of the clip.
Every texture is copied as it is, so nothing is baked again and the picture
does not change.  The archive is written through sogst_io's own writers,
which recompute the streaming offsets and verify them.

    python mux_sogst_audio.py --in clip.sogst --out clip.sogst --audio mix.mp3
    python mux_sogst_audio.py --in clip.sogst --out silent.sogst --remove

--in and --out may be the same file: the new archive replaces it only when
it is complete.
"""

import argparse
import json
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sogst_io import (  # noqa: E402
    SOGST_AUDIO_ENTRIES,
    SOGST_FORMAT_ID,
    SOGST_VERSION,
    report_output,
    write_sogst,
    write_sogst_streamed,
)

MIME_BY_EXTENSION = {os.path.splitext(name)[1]: mime for mime, name in SOGST_AUDIO_ENTRIES.items()}


def read_audio(path: str) -> tuple[bytes, str]:
    """An audio file as (bytes, MIME type), judged by its extension."""
    mime = MIME_BY_EXTENSION.get(os.path.splitext(path)[1].lower())
    if mime is None:
        raise ValueError(f'{path}: the soundtrack must be one of {", ".join(sorted(MIME_BY_EXTENSION))}')
    with open(path, 'rb') as f:
        return f.read(), mime


def mux(src: str, dst: str, audio) -> dict:
    """Write `src` to `dst` with the soundtrack `audio`, (bytes, MIME type), or
    with none.  Returns the manifest that was read, without its audio group."""
    with zipfile.ZipFile(src) as zf:
        # ZipFile.read verifies each entry's CRC-32, so damage is not copied on.
        meta = json.loads(zf.read('meta.json'))
        if meta.get('format') != SOGST_FORMAT_ID or meta.get('version') != SOGST_VERSION:
            raise ValueError(f'{src}: format {meta.get("format")!r} version {meta.get("version")!r}, '
                             f'expected {SOGST_FORMAT_ID!r} version {SOGST_VERSION}')
        old = set((meta.pop('audio', None) or {}).get('files', []))
        kept = [i for i in zf.infolist() if i.filename != 'meta.json' and i.filename not in old]
        entries = [(i.filename, zf.read(i)) for i in kept]
        # reveal_bytes is the end of an entry: the start of the next one.
        ends = [i.header_offset for i in zf.infolist()][1:] + [zf.start_dir]
        ending_at = {end: i.filename for i, end in zip(zf.infolist(), ends)}

    folder = os.path.dirname(os.path.abspath(dst))
    handle, tmp = tempfile.mkstemp(prefix='.mux-', suffix='.sogst', dir=folder)
    os.close(handle)
    try:
        if 'streams' in meta:
            last = ending_at.get(meta['streams'].get('reveal_bytes'))
            names = [name for name, _ in entries]
            if last not in names:
                raise ValueError(f'{src}: streams.reveal_bytes is not the end of an entry')
            write_sogst_streamed(tmp, dict(meta, streams=dict(meta['streams'])), entries, names.index(last), audio)
        else:
            write_sogst(tmp, meta, dict(entries), audio)
        os.chmod(tmp, os.stat(src).st_mode & 0o777)
        os.replace(tmp, dst)
    except BaseException:
        os.unlink(tmp)
        raise
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--in', dest='src', required=True, help='the .sogst to read')
    ap.add_argument('--out', dest='dst', required=True, help='the .sogst to write (may be the same file)')
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument('--audio', help='the soundtrack: .mp3, .m4a (AAC), .ogg (Opus) or .flac')
    what.add_argument('--remove', action='store_true', help='take the soundtrack out')
    args = ap.parse_args(argv)
    mux(args.src, args.dst, None if args.remove else read_audio(args.audio))
    report_output(args.dst)


if __name__ == '__main__':
    main()
