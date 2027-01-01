from agent_replay.sessions.archive import MirrorRoot


def test_append_is_incremental_and_rewrite_keeps_version(env):
    conn, archive, tmp = env
    src_dir = tmp / "src"
    src_dir.mkdir()
    f = src_dir / "a.jsonl"
    f.write_bytes(b'{"n":1}\n')
    root = MirrorRoot("t", src_dir, "t/files")

    assert archive.mirror_roots([root]) == ["t/files/a.jsonl"]
    assert archive.path("t/files/a.jsonl").read_bytes() == b'{"n":1}\n'
    # Unchanged: no work.
    assert archive.mirror_roots([root]) == []

    with open(f, "ab") as fh:
        fh.write(b'{"n":2}\n')
    archive.mirror_roots([root])
    assert archive.path("t/files/a.jsonl").read_bytes() == b'{"n":1}\n{"n":2}\n'
    gen = conn.execute("SELECT index_generation, versions FROM archive_files").fetchone()
    assert tuple(gen) == (0, 0)  # an append does not force a full re-parse

    # Rewritten with different content: old copy kept, generation bumped.
    f.write_bytes(b'{"n":9}\n')
    archive.mirror_roots([root])
    assert archive.path("t/files/a.jsonl").read_bytes() == b'{"n":9}\n'
    row = conn.execute("SELECT index_generation, versions FROM archive_files").fetchone()
    assert tuple(row) == (1, 1)
    versions = list((tmp / "archive" / ".versions").rglob("a.jsonl.*"))
    assert len(versions) == 1 and versions[0].read_bytes() == b'{"n":1}\n{"n":2}\n'


def test_deleted_original_is_kept(env):
    conn, archive, tmp = env
    src_dir = tmp / "src"
    src_dir.mkdir()
    f = src_dir / "b.jsonl"
    f.write_bytes(b"x\n")
    root = MirrorRoot("t", src_dir, "t/files")
    archive.mirror_roots([root])
    f.unlink()
    archive.mirror_roots([root])
    assert archive.path("t/files/b.jsonl").read_bytes() == b"x\n"
    assert conn.execute("SELECT origin_missing FROM archive_files").fetchone()[0] == 1


def test_export_growth_keeps_no_version_but_shrinking_does(env):
    conn, archive, tmp = env
    archive.write_export("t", "t/x.json", "db", b"12345", append=False)
    archive.write_export("t", "t/x.json", "db", b"1234567", append=False)
    assert not (tmp / "archive" / ".versions").exists()
    archive.write_export("t", "t/x.json", "db", b"12", append=False)
    assert len(list((tmp / "archive" / ".versions").rglob("x.json.*"))) == 1


def test_edit_in_the_middle_plus_growth_is_not_treated_as_append(env):
    conn, archive, tmp = env
    src_dir = tmp / "src"
    src_dir.mkdir()
    f = src_dir / "c.jsonl"
    original = b"".join(b'{"n":%05d}\n' % i for i in range(2000))  # ~24 KB
    f.write_bytes(original)
    root = MirrorRoot("t", src_dir, "t/files")
    archive.mirror_roots([root])
    edited = bytearray(original)
    edited[10000:10005] = b"XXXXX"
    f.write_bytes(bytes(edited) + b'{"n":"new"}\n')
    archive.mirror_roots([root])
    assert archive.path("t/files/c.jsonl").read_bytes() == f.read_bytes()
    versions = list((tmp / "archive" / ".versions").rglob("c.jsonl.*"))
    assert len(versions) == 1 and versions[0].read_bytes() == original


def test_equal_length_divergent_export_keeps_a_version(env):
    conn, archive, tmp = env
    archive.write_export("t", "t/y.jsonl", "db", b'{"a":1}\n', append=False)
    archive.write_export("t", "t/y.jsonl", "db", b'{"a":2}\n', append=False)
    assert len(list((tmp / "archive" / ".versions").rglob("y.jsonl.*"))) == 1
    # Every divergent revision is kept, also in quick succession, and names never collide.
    archive.write_export("t", "t/y.jsonl", "db", b'{"a":3}\n', append=False)
    archive.write_export("t", "t/y.jsonl", "db", b"{}\n", append=False)
    kept = sorted(p.read_bytes() for p in (tmp / "archive" / ".versions").rglob("y.jsonl.*"))
    assert kept == sorted([b'{"a":1}\n', b'{"a":2}\n', b'{"a":3}\n'])
    # Pure growth at the end is not a divergence.
    archive.write_export("t", "t/y.jsonl", "db", b"{}\n{}\n", append=False)
    assert len(list((tmp / "archive" / ".versions").rglob("y.jsonl.*"))) == 3


def test_sampled_append_gets_a_deferred_full_check(env, monkeypatch):
    """A large file appended after a sampled check is compared in full later, even unchanged."""
    import agent_replay.sessions.archive as arch

    conn, archive, tmp = env
    monkeypatch.setattr(arch, "FULL_VERIFY_MAX", 1024)  # treat small test files as "large"
    monkeypatch.setattr(arch, "SAMPLE_WINDOWS", 4)
    monkeypatch.setattr(arch, "SAMPLE_BYTES", 64)
    src_dir = tmp / "src"
    src_dir.mkdir()
    f = src_dir / "big.jsonl"
    original = b"".join(b'{"n":%06d}\n' % i for i in range(5000))  # ~60 KB
    f.write_bytes(original)
    root = MirrorRoot("t", src_dir, "t/files")
    archive.mirror_roots([root])  # first copy, fully verified
    # Rewrite an unsampled region and grow the file, right after a full check.
    edited = bytearray(original)
    edited[30001:30004] = b"ZZZ"
    f.write_bytes(bytes(edited) + b'{"n":"x"}\n')
    archive.mirror_roots([root])  # sampled check misses it, appends
    assert conn.execute("SELECT verified FROM archive_files").fetchone()[0] == 0
    # Once the interval has passed, the next sync compares in full and repairs the copy.
    archive._verified_at.clear()
    archive.mirror_roots([root])
    assert archive.path("t/files/big.jsonl").read_bytes() == f.read_bytes()
    assert len(list((tmp / "archive" / ".versions").rglob("big.jsonl.*"))) == 1
