# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Solipsist Studios Inc. (https://solipsist.studio)

"""The soundtrack (spec section 4.9), and putting one into an existing archive."""

import json
import zipfile

import numpy as np
import pytest

import make_sogst_fixture as fixture
import mux_sogst_audio as muxer
from eval_render import decode_sogst_fields
from sogst_io import SOGST_AUDIO_ENTRIES, write_sogst_streamed
from sogst_pack import pack_sogst

pytest.importorskip("PIL", reason="pack_sogst encodes webp textures")

SOUND = (b"ID3" + bytes(range(256)) * 9, "audio/mpeg")


@pytest.fixture(params=["streamed", "whole"])
def clip(request, tmp_path):
    fields, meta = fixture.build_fixture(count=600, degree=2, include_sh=False, seed=9)
    path = tmp_path / "clip.sogst"
    pack_sogst(str(path), fields, meta["time_min"], meta["time_max"], meta["fps"], shn_count=0,
               segment_duration=0.1 if request.param == "streamed" else 0)
    return path


def entries(path):
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        return [(i.filename, zf.read(i)) for i in zf.infolist()]


def manifest(path):
    return json.loads(entries(path)[0][1])


def test_the_sound_follows_the_manifest_and_nothing_else_changes(clip, tmp_path):
    out = tmp_path / "sound.sogst"
    muxer.mux(str(clip), str(out), SOUND)
    before, after = entries(clip), entries(out)
    assert after[1] == ("audio.mp3", SOUND[0]) and after[2:] == before[1:]
    meta = manifest(out)
    assert meta.pop("audio") == {"mime": "audio/mpeg", "files": ["audio.mp3"]}
    plain = manifest(clip)
    if "streams" in plain:
        grown = 30 + len("audio.mp3") + len(SOUND[0]) + len(after[0][1]) - len(before[0][1])
        for key in ("reveal_bytes", "geometry_bytes"):
            assert meta["streams"].pop(key) == plain["streams"].pop(key) + grown
    assert meta == plain
    header, fields = decode_sogst_fields(str(out))
    header0, fields0 = decode_sogst_fields(str(clip))
    assert header == header0 and all(np.array_equal(fields[k], fields0[k]) for k in fields0)
    with zipfile.ZipFile(out) as zf:
        assert all(i.compress_type == 0 and not i.flag_bits & 9 and not i.extra for i in zf.infolist())


def test_replacing_and_removing_in_place_gives_back_the_first_file(clip):
    first = clip.read_bytes()
    muxer.mux(str(clip), str(clip), SOUND)
    muxer.mux(str(clip), str(clip), (b"fLaC-other", "audio/flac"))
    assert [n for n, _ in entries(clip) if n.startswith("audio")] == ["audio.flac"]
    muxer.mux(str(clip), str(clip), None)
    assert clip.read_bytes() == first
    assert [p.name for p in clip.parent.iterdir()] == ["clip.sogst"]     # no temporary file left


def test_a_failure_leaves_the_file_as_it_was(clip):
    first = clip.read_bytes()
    for bad in [(b"x", "audio/wav"), (b"", "audio/mpeg")]:
        with pytest.raises(ValueError):
            muxer.mux(str(clip), str(clip), bad)
    assert clip.read_bytes() == first and len(list(clip.parent.iterdir())) == 1


def test_a_damaged_archive_is_refused(clip, tmp_path):
    data = bytearray(clip.read_bytes())
    at = data.index(b"RIFF") + 60
    data[at] ^= 0xFF
    clip.write_bytes(data)
    with pytest.raises(zipfile.BadZipFile):
        muxer.mux(str(clip), str(tmp_path / "out.sogst"), SOUND)


def test_the_command_judges_the_format_by_the_extension(clip, tmp_path):
    for mime, name in SOGST_AUDIO_ENTRIES.items():
        sound = tmp_path / name
        sound.write_bytes(b"sound")
        muxer.main(["--in", str(clip), "--out", str(clip), "--audio", str(sound)])
        assert manifest(clip)["audio"] == {"mime": mime, "files": [name]}
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"sound")
    with pytest.raises(ValueError, match="must be one of"):
        muxer.main(["--in", str(clip), "--out", str(clip), "--audio", str(wav)])


def test_a_manifest_that_names_a_sound_needs_one(tmp_path):
    with pytest.raises(ValueError, match="no soundtrack was given"):
        write_sogst_streamed(str(tmp_path / "x.sogst"), {"audio": {}}, [("a", b"b")], 0)
