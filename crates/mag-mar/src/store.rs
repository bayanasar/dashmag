//! The blobs a member keeps, by hash: a job's inputs, a part's weights and results, each named by
//! its content's hash as the graph names it (`mag_by::Blob`).
//!
//! A hash is `sha256:` and the 64 lowercase hexadecimal digits of the content's SHA-256. A blob
//! is kept only once its bytes are checked against it: they are written to a file of their own in
//! the store, hashed as they are written, and only when both their count and their hash are the
//! blob's is the file moved to its name, so that no reader ever finds a blob half written or
//! wrong. A hash of another form cannot be checked, and no blob is kept under it.
//!
//! The store is a directory of mode 0700 on Unix, each blob a file named by its hash's digits.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use mag_by::Blob;
use ring::digest;

/// The form every hash a blob is kept under has: this, then 64 lowercase hexadecimal digits.
pub const SHA256: &str = "sha256:";

/// The bytes read at a time while a blob is kept.
const CHUNK: usize = 1 << 20;

/// The blobs a member keeps.
#[derive(Debug)]
pub struct Store {
    dir: PathBuf,
    /// Counts the files blobs are written to before they are checked, so that two at once in one
    /// process never share one.
    writing: AtomicU64,
    /// Blobs kept by [`Store::put_unsynced`] and not yet synced.
    unsynced: Mutex<Vec<PathBuf>>,
}

impl Store {
    /// The store in `dir`, made if it is not there, and of mode 0700 on Unix when made.
    pub fn open(dir: impl Into<PathBuf>) -> io::Result<Store> {
        let dir = dir.into();
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(&dir)?;
        Ok(Store {
            dir,
            writing: AtomicU64::new(0),
            unsynced: Mutex::new(Vec::new()),
        })
    }

    /// The hash of every blob kept, in order: the files named by a hash's digits, not the ones
    /// being written.
    pub fn hashes(&self) -> io::Result<Vec<String>> {
        let mut hashes = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let name = entry?.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let hash = format!("{SHA256}{name}");
            if digits(&hash).is_ok() {
                hashes.push(hash);
            }
        }
        hashes.sort();
        Ok(hashes)
    }

    /// Removes the blob of `hash`, synced so that it stays removed: whether it was kept.
    pub fn remove(&self, hash: &str) -> io::Result<bool> {
        let gone = self.unlink(hash)?;
        if gone {
            fs::File::open(&self.dir)?.sync_all()?;
        }
        Ok(gone)
    }

    /// [`Store::remove`]s each of `hashes`, the directory synced once after them all, not once
    /// each: how many were removed, and what could not be done, with why: a blob not removed by
    /// its hash, or the sync by the store's directory.
    pub fn remove_all(&self, hashes: &[String]) -> (usize, Vec<(String, io::Error)>) {
        let (mut removed, mut failed) = (0, Vec::new());
        for hash in hashes {
            match self.unlink(hash) {
                Ok(gone) => removed += usize::from(gone),
                Err(e) => failed.push((hash.clone(), e)),
            }
        }
        if removed > 0
            && let Err(e) = fs::File::open(&self.dir).and_then(|d| d.sync_all())
        {
            failed.push((self.dir.display().to_string(), e));
        }
        (removed, failed)
    }

    /// Unlinks the blob of `hash`, not synced: whether it was kept.
    fn unlink(&self, hash: &str) -> io::Result<bool> {
        let Some(path) = self.path(hash) else {
            return Ok(false);
        };
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Where the blob of `hash` is, if it is kept.
    pub fn path(&self, hash: &str) -> Option<PathBuf> {
        let path = self.dir.join(digits(hash).ok()?);
        path.is_file().then_some(path)
    }

    /// Keeps `blob`, its bytes read from `from` to its end, once they are checked; where it is
    /// kept. A blob already kept is kept as it is, and `from` is read and checked all the same.
    pub fn keep(&self, blob: &Blob, from: &mut dyn Read) -> Result<PathBuf, StoreError> {
        digits(&blob.hash)?;
        self.write(from, true, |bytes, hash| {
            if bytes != blob.bytes {
                Err(StoreError::Bytes {
                    hash: blob.hash.clone(),
                    expected: blob.bytes,
                    read: bytes,
                })
            } else if hash != blob.hash {
                Err(StoreError::Hash {
                    expected: blob.hash.clone(),
                    read: hash.to_string(),
                })
            } else {
                Ok(())
            }
        })
        .map(|(path, _, _)| path)
    }

    /// Keeps what `from` holds to its end under its own hash, as the door does with a file the
    /// host hands in: where it is kept, its hash and its bytes.
    pub fn put(&self, from: &mut dyn Read) -> Result<(PathBuf, String, u64), StoreError> {
        self.write(from, true, |_, _| Ok(()))
    }

    /// Keeps what `from` holds as [`Store::put`] does, without syncing it: a reader finds it
    /// whole and checked at once, and it is on the disk once [`Store::sync`] returns. For many
    /// small blobs at once, as the results of a job's items, which one sync then covers. Nothing
    /// that names it may be made durable before that sync: a crash may lose it.
    pub fn put_unsynced(&self, from: &mut dyn Read) -> Result<(PathBuf, String, u64), StoreError> {
        let kept = self.write(from, false, |_, _| Ok(()))?;
        self.unsynced
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(kept.0.clone());
        Ok(kept)
    }

    /// Syncs the blobs [`Store::put_unsynced`] kept, if any: on Linux with one `syncfs` of the
    /// store's file system, elsewhere each file in turn.
    pub fn sync(&self) -> io::Result<()> {
        let pending = std::mem::take(&mut *self.unsynced.lock().unwrap_or_else(|e| e.into_inner()));
        if pending.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let dir = File::open(&self.dir)?;
            // SAFETY: `syncfs` reads only the descriptor, which `dir` holds open for the call.
            if unsafe { libc::syncfs(dir.as_raw_fd()) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(not(target_os = "linux"))]
        for path in &pending {
            File::open(path)?.sync_all()?;
        }
        Ok(())
    }

    /// Writes `from` to a file of its own, hashing it, and moves it to its hash's name once
    /// `check` takes its count and hash; removes it otherwise.
    fn write(
        &self,
        from: &mut dyn Read,
        sync: bool,
        check: impl FnOnce(u64, &str) -> Result<(), StoreError>,
    ) -> Result<(PathBuf, String, u64), StoreError> {
        let writing = self.dir.join(format!(
            ".writing-{}-{}",
            std::process::id(),
            self.writing.fetch_add(1, Ordering::Relaxed)
        ));
        let written = (|| {
            let mut file = File::create(&writing)?;
            let (bytes, hash) = copy_hashing(from, &mut file)?;
            if let Err(e) = check(bytes, &hash) {
                return Ok(Err(e));
            }
            if sync {
                file.sync_all()?;
            }
            let kept = self.dir.join(&hash[SHA256.len()..]);
            // Kept already, whole, and perhaps synced: a copy not synced does not take its place,
            // which a crash before the next sync could leave empty.
            if !sync && fs::metadata(&kept).is_ok_and(|m| m.is_file() && m.len() == bytes) {
                drop(file);
                fs::remove_file(&writing)?;
                return Ok(Ok((kept, hash, bytes)));
            }
            fs::rename(&writing, &kept)?;
            Ok(Ok((kept, hash, bytes)))
        })();
        match written {
            Ok(Ok(kept)) => Ok(kept),
            Ok(Err(e)) => {
                let _ = fs::remove_file(&writing);
                Err(e)
            }
            Err(e) => {
                let _ = fs::remove_file(&writing);
                Err(StoreError::Io(e))
            }
        }
    }

    /// Keeps `blob` from the file at `path`, as [`Store::keep`] does.
    pub fn keep_file(&self, blob: &Blob, path: &Path) -> Result<PathBuf, StoreError> {
        self.keep(blob, &mut open(path)?)
    }

    /// Keeps the file at `path` under its own hash, as [`Store::put`] does.
    pub fn put_file(&self, path: &Path) -> Result<(PathBuf, String, u64), StoreError> {
        self.put(&mut open(path)?)
    }

    /// Keeps the file at `path` under its own hash, as [`Store::put_unsynced`] does.
    pub fn put_file_unsynced(&self, path: &Path) -> Result<(PathBuf, String, u64), StoreError> {
        self.put_unsynced(&mut open(path)?)
    }
}

fn open(path: &Path) -> Result<File, StoreError> {
    File::open(path).map_err(|error| StoreError::Open {
        path: path.to_path_buf(),
        error: error.to_string(),
    })
}

/// The hash of the file at `path`, in the form blobs are kept under, and its bytes, read without
/// keeping it: to know which blob a file is before it is taken in.
pub fn hash_file(path: &Path) -> Result<(String, u64), StoreError> {
    let (bytes, hash) = copy_hashing(&mut open(path)?, &mut io::sink()).map_err(StoreError::Io)?;
    Ok((hash, bytes))
}

/// The hash of `bytes`, in the form blobs are kept under.
pub fn hash_of(bytes: &[u8]) -> String {
    hex(digest::digest(&digest::SHA256, bytes).as_ref())
}

/// Copies `from` to its end into `to`, hashing it: the bytes copied and their hash.
fn copy_hashing(from: &mut dyn Read, to: &mut dyn Write) -> io::Result<(u64, String)> {
    let mut context = digest::Context::new(&digest::SHA256);
    let mut buf = vec![0; CHUNK];
    let mut bytes = 0u64;
    loop {
        let n = match from.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        context.update(&buf[..n]);
        to.write_all(&buf[..n])?;
        bytes += n as u64;
    }
    Ok((bytes, hex(context.finish().as_ref())))
}

fn hex(digest: &[u8]) -> String {
    let mut s = String::with_capacity(SHA256.len() + 2 * digest.len());
    s.push_str(SHA256);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// The digits of a hash of the form blobs are kept under.
fn digits(hash: &str) -> Result<&str, StoreError> {
    hash.strip_prefix(SHA256)
        .filter(|d| d.len() == 64 && d.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .ok_or_else(|| StoreError::Form(hash.to_string()))
}

/// Why a blob was not kept.
#[derive(Debug)]
#[non_exhaustive]
pub enum StoreError {
    /// The hash is not `sha256:` and 64 lowercase hexadecimal digits, so the bytes cannot be
    /// checked against it.
    Form(String),
    /// The bytes read were not as many as the blob has.
    Bytes {
        hash: String,
        expected: u64,
        read: u64,
    },
    /// The bytes read were as many as the blob has, and their hash another.
    Hash { expected: String, read: String },
    /// The file to keep it from could not be opened.
    Open { path: PathBuf, error: String },
    /// Writing it to the store failed.
    Io(io::Error),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::Form(hash) => write!(
                f,
                "the hash `{hash}` is not {SHA256} and 64 lowercase hexadecimal digits, so no \
                 bytes can be checked against it"
            ),
            StoreError::Bytes {
                hash,
                expected,
                read,
            } => write!(
                f,
                "the blob {hash} has {expected} bytes, and {read} were read"
            ),
            StoreError::Hash { expected, read } => {
                write!(f, "the bytes read for the blob {expected} hash to {read}")
            }
            StoreError::Open { path, error } => write!(f, "{}: {error}", path.display()),
            StoreError::Io(error) => write!(f, "the store: {error}"),
        }
    }
}

impl std::error::Error for StoreError {}

#[cfg(test)]
mod tests {
    use super::*;
    use mag_by::Trust;

    /// A store in a directory of its own under the system's temporary directory, removed after.
    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Temp {
            let dir =
                std::env::temp_dir().join(format!("mag-mar-store-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            Temp(dir)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn blob(bytes: &[u8]) -> Blob {
        Blob {
            hash: hash_of(bytes),
            bytes: bytes.len() as u64,
            keep: Trust::Site,
        }
    }

    /// The files in the store, by name, the ones being written among them.
    #[test]
    fn a_blob_removed_is_kept_no_more_and_one_not_kept_is_not_removed() {
        let temp = Temp::new("remove");
        let store = Store::open(temp.0.join("blobs")).unwrap();
        let (_, hash, _) = store.put(&mut &b"gone"[..]).unwrap();
        let (_, other, _) = store.put(&mut &b"stays"[..]).unwrap();
        assert!(store.remove(&hash).unwrap());
        assert!(store.path(&hash).is_none());
        assert!(!store.remove(&hash).unwrap());
        assert!(!store.remove("not a hash").unwrap());
        assert_eq!(store.hashes().unwrap(), std::slice::from_ref(&other));
        // Many at once: those kept removed, the rest not counted.
        let (_, third, _) = store.put(&mut &b"third"[..]).unwrap();
        let (removed, failed) = store.remove_all(&[other, hash, third, "not a hash".into()]);
        assert_eq!(removed, 2);
        assert!(failed.is_empty());
        assert!(store.hashes().unwrap().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_blob_kept_whole_is_not_replaced_by_a_copy_not_synced_and_one_cut_short_is() {
        use std::os::unix::fs::MetadataExt;
        let temp = Temp::new("unsynced");
        let store = Store::open(temp.0.join("blobs")).unwrap();
        let (path, hash, _) = store.put(&mut &b"kept whole"[..]).unwrap();
        let inode = |p: &Path| fs::metadata(p).unwrap().ino();
        let before = inode(&path);
        let (again, same, _) = store.put_unsynced(&mut &b"kept whole"[..]).unwrap();
        assert_eq!((&again, &same), (&path, &hash));
        assert_eq!(inode(&path), before, "the synced file stays");
        assert_eq!(
            files(&temp.0.join("blobs")).len(),
            1,
            "no file being written is left"
        );
        // Cut short, as a crash may leave it: the copy takes its place.
        fs::write(&path, b"kept").unwrap();
        store.put_unsynced(&mut &b"kept whole"[..]).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"kept whole");
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn the_hash_is_sha256_in_lowercase_hexadecimal() {
        // FIPS 180-2's example, "abc".
        assert_eq!(
            hash_of(b"abc"),
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hash_of(b""),
            "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn a_blob_is_kept_under_its_hash_once_checked_and_found_by_it() {
        let temp = Temp::new("kept");
        let store = Store::open(&temp.0).unwrap();
        let bytes: Vec<u8> = (0..3 * CHUNK + 17).map(|i| (i % 251) as u8).collect();
        let b = blob(&bytes);
        assert_eq!(store.path(&b.hash), None);
        let kept = store.keep(&b, &mut &bytes[..]).unwrap();
        assert_eq!(fs::read(&kept).unwrap(), bytes);
        assert_eq!(store.path(&b.hash), Some(kept.clone()));
        assert_eq!(files(&temp.0), [b.hash[SHA256.len()..].to_string()]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&temp.0).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
        // Kept again: the same file, the same bytes.
        assert_eq!(store.keep(&b, &mut &bytes[..]).unwrap(), kept);
        assert_eq!(fs::read(&kept).unwrap(), bytes);
        // From a file.
        let source = temp.0.join("source");
        fs::write(&source, b"abc").unwrap();
        let abc = store.keep_file(&blob(b"abc"), &source).unwrap();
        assert_eq!(fs::read(&abc).unwrap(), b"abc");
        // Put under its own hash: the same file as kept by it.
        assert_eq!(
            store.put_file(&source).unwrap(),
            (abc.clone(), hash_of(b"abc"), 3)
        );
        assert_eq!(
            store.put(&mut &b"put"[..]).unwrap(),
            (
                temp.0.join(&hash_of(b"put")[SHA256.len()..]),
                hash_of(b"put"),
                3
            )
        );
        assert_eq!(
            store.path(&hash_of(b"put")),
            Some(temp.0.join(&hash_of(b"put")[7..]))
        );
        assert!(matches!(
            store.put_file(&temp.0.join("missing")),
            Err(StoreError::Open { .. })
        ));
        assert_eq!(hash_file(&source).unwrap(), (hash_of(b"abc"), 3));
        assert!(matches!(
            hash_file(&temp.0.join("missing")),
            Err(StoreError::Open { .. })
        ));
    }

    #[test]
    fn bytes_that_are_not_the_blobs_are_not_kept_and_leave_nothing() {
        let temp = Temp::new("refused");
        let store = Store::open(&temp.0).unwrap();
        let b = blob(b"the blob's bytes");
        // Too few, too many.
        for wrong in [&b"the blob's byte"[..], &b"the blob's bytes!"[..]] {
            match store.keep(&b, &mut &wrong[..]) {
                Err(StoreError::Bytes { expected, read, .. }) => {
                    assert_eq!((expected, read), (16, wrong.len() as u64))
                }
                other => panic!("{other:?}"),
            }
        }
        // As many, and other bytes.
        match store.keep(&b, &mut &b"the blob's BYTES"[..]) {
            Err(StoreError::Hash { expected, read }) => {
                assert_eq!(expected, b.hash);
                assert_eq!(read, hash_of(b"the blob's BYTES"));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(store.path(&b.hash), None);
        assert!(files(&temp.0).is_empty(), "{:?}", files(&temp.0));
        // A file that is not there.
        assert!(matches!(
            store.keep_file(&b, &temp.0.join("missing")),
            Err(StoreError::Open { .. })
        ));
    }

    #[test]
    fn the_hashes_kept_are_listed_and_nothing_else_in_the_store() {
        let temp = Temp::new("hashes");
        let store = Store::open(&temp.0).unwrap();
        assert!(store.hashes().unwrap().is_empty());
        let (_, b, _) = store.put(&mut &b"b"[..]).unwrap();
        let (_, a, _) = store.put(&mut &b"a"[..]).unwrap();
        // A file being written, and one of no hash's form: not blobs.
        fs::write(temp.0.join(".writing-1"), b"x").unwrap();
        fs::write(temp.0.join("ABC"), b"x").unwrap();
        let mut expected = vec![a, b];
        expected.sort();
        assert_eq!(store.hashes().unwrap(), expected);
    }

    #[test]
    fn a_hash_of_another_form_is_neither_kept_nor_found() {
        let temp = Temp::new("form");
        let store = Store::open(&temp.0).unwrap();
        let good = hash_of(b"x");
        let digits = &good[SHA256.len()..];
        for hash in [
            digits.to_string(),
            format!("sha512:{digits}"),
            format!("{SHA256}{}", digits.to_uppercase()),
            format!("{SHA256}{}", &digits[1..]),
            format!("{SHA256}{digits}0"),
            format!("{SHA256}{}g", &digits[1..]),
            format!("{SHA256}../{}", &digits[3..]),
        ] {
            let b = Blob {
                hash: hash.clone(),
                bytes: 1,
                keep: Trust::Site,
            };
            assert!(
                matches!(store.keep(&b, &mut &b"x"[..]), Err(StoreError::Form(h)) if h == hash),
                "{hash}"
            );
            assert_eq!(store.path(&hash), None, "{hash}");
        }
        assert!(files(&temp.0).is_empty());
    }
}
