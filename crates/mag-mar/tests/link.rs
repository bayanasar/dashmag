//! Two members over loopback: authenticated by the pool's authority, refused for each reason a
//! link refuses, one channel per job, and a large tensor byte for byte.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Dtype, Stamp, Start, TakeBack, Tensor};
use mag_mar::issue::Authority;
use mag_mar::{
    Channel, ChannelEnd, Credentials, Link, LinkError, MAX_HEADER, MAX_WORD, Receiver, Refused,
    Sender, Side, TlsLink,
};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};

fn credentials(authority: &Authority, member: &str) -> Credentials {
    let issued = authority.issue(member, 1).unwrap();
    Credentials::from_pem(
        member,
        authority.certificate(),
        &issued.certificate,
        &issued.key,
    )
    .unwrap()
}

/// A member that answers on loopback.
fn bound(authority: &Authority, member: &str) -> TlsLink {
    TlsLink::bind(credentials(authority, member), "127.0.0.1:0").unwrap()
}

fn address(link: &TlsLink) -> String {
    link.local_addr().unwrap().to_string()
}

/// How long a test waits for what must come before it says that it never did. It is no claim
/// about time: the machine the tests run on may hold a program still for seconds. Where a link is
/// to give something up at its deadline, the other end stays for as long as the link would wait
/// without one, so that the failure the link gives says which it was.
const HUNG: Duration = Duration::from_secs(120);

/// Runs `f` on a thread of its own, and fails if it has not finished within `limit`: a test of a
/// link that would wait for ever fails, instead of hanging.
fn within<T: Send + 'static>(limit: Duration, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, finished) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let _ = done.send(f());
    });
    match finished.recv_timeout(limit) {
        Ok(t) => t,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("still waiting after {limit:?}"),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => panic!("the test's thread failed"),
    }
}

/// The first of `f`'s answers at `from`, twice that, and so on, up to a minute: for what holds
/// at any scale of time a machine keeps up with, `f` answering none where it did not.
fn at_some_scale<T>(from: Duration, mut f: impl FnMut(Duration) -> Option<T>) -> T {
    let mut scale = from;
    loop {
        if let Some(t) = f(scale) {
            return t;
        }
        scale *= 2;
        assert!(scale < Duration::from_secs(60), "at no scale from {from:?}");
    }
}

/// A channel between `server` and `laptop` for job `j`: the server's end and the laptop's.
fn channel(server: &TlsLink, laptop: TlsLink) -> (mag_mar::TlsChannel, mag_mar::TlsChannel) {
    let at = address(server);
    let (accepted, dialled) = meet(server, &["laptop"], move || laptop.open("server", &at, "j"));
    (accepted.unwrap(), dialled.unwrap())
}

/// `bytes` bytes, a pattern of its own for each `seed`.
fn pattern(bytes: usize, seed: usize) -> Vec<u8> {
    (0..bytes)
        .map(|i| (i * (31 + 2 * seed) + i / 4093 + seed) as u8)
        .collect()
}

/// Writes a key file readable by its owner alone, as `certs` does.
fn write_key(path: &std::path::Path, key: &str) {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options
        .open(path)
        .unwrap()
        .write_all(key.as_bytes())
        .unwrap();
}

/// `server` accepts what `expected` allows while `dial` runs on another thread; both results.
fn meet<T: Send + 'static>(
    server: &TlsLink,
    expected: &[&str],
    dial: impl FnOnce() -> T + Send + 'static,
) -> (Result<mag_mar::TlsChannel, LinkError>, T) {
    let dialling = thread::spawn(dial);
    let accepted = server.accept(expected);
    (accepted, dialling.join().unwrap())
}

#[test]
fn two_members_authenticate_each_other_and_exchange_words() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let laptop_serial = laptop.credentials().identity().serial;
    let at = address(&server);
    let (accepted, dialled) = meet(&server, &["workstation", "laptop"], move || {
        laptop.open("server", &at, "label").map(|c| (c, laptop))
    });
    let mut on_server = accepted.unwrap();
    let (mut on_laptop, _laptop) = dialled.unwrap();

    // Each end knows the other by the member its certificate names, and that certificate's
    // serial.
    assert_eq!(on_server.peer().member, "laptop");
    assert_eq!(on_server.peer().serial, laptop_serial);
    assert_eq!(on_laptop.peer().member, "server");
    assert_eq!(
        on_laptop.peer().serial,
        server.credentials().identity().serial
    );
    assert_eq!((on_server.job(), on_laptop.job()), ("label", "label"));

    let back = TakeBack::Member {
        member: "laptop".into(),
        deadline_seconds: 2.0,
    };
    on_server.send_word(&back).unwrap();
    assert_eq!(on_laptop.recv_word::<TakeBack>().unwrap(), back);
    let stamp = Stamp {
        by: Some("someone".into()),
        devices: None,
        priority_ceiling: Some(2),
    };
    on_laptop.send_word(&stamp).unwrap();
    assert_eq!(on_server.recv_word::<Stamp>().unwrap(), stamp);

    // A word of another kind than the one asked for is refused as that.
    on_laptop.send_word(&stamp).unwrap();
    assert!(matches!(
        on_server.recv_word::<TakeBack>(),
        Err(LinkError::Word(_))
    ));

    // A word that came with a body, and a tensor whose body is not its length, are refused;
    // the body is still there to be read.
    on_laptop
        .send(&serde_json::to_vec(&stamp).unwrap(), b"xyz")
        .unwrap();
    assert!(matches!(
        on_server.recv_word::<Stamp>(),
        Err(LinkError::Body {
            expected: 0,
            found: 3
        })
    ));
    on_server.read_body(&mut [0; 3]).unwrap();
    let tensor = Tensor {
        from: "b0".into(),
        to: None,
        step: 0,
        arrangement: 0,
        dtype: Dtype::U8,
        shape: vec![4],
        bytes: 4,
    };
    on_laptop
        .send(&serde_json::to_vec(&tensor).unwrap(), b"xyz")
        .unwrap();
    assert!(matches!(
        on_server.recv_tensor(),
        Err(LinkError::Body {
            expected: 4,
            found: 3
        })
    ));
    on_server.read_body(&mut [0; 3]).unwrap();

    // A word longer than a header may be goes as a body, and is taken as the word; one longer
    // than a word may be is refused before it is sent.
    let long = Stamp {
        by: Some("x".repeat(MAX_HEADER as usize)),
        ..stamp.clone()
    };
    thread::scope(|s| {
        let sent = s.spawn(|| on_laptop.send_word(&long));
        assert_eq!(on_server.recv_word::<Stamp>().unwrap(), long);
        sent.join().unwrap().unwrap();
    });
    let too_long = Stamp {
        by: Some("x".repeat(MAX_WORD as usize)),
        ..stamp
    };
    assert!(matches!(
        on_laptop.send_word(&too_long),
        Err(LinkError::WordTooLong { bytes }) if bytes > MAX_WORD
    ));

    on_laptop.close().unwrap();
    assert!(matches!(on_server.recv(), Err(LinkError::Closed)));
}

#[test]
fn either_member_may_dial() {
    let pool = Authority::new(1).unwrap();
    let workstation = bound(&pool, "workstation");
    let server = Arc::new(bound(&pool, "server"));
    let at = address(&server);
    let w = TlsLink::new(credentials(&pool, "workstation")).unwrap();
    let (accepted, dialled) = meet(&server, &["workstation"], move || {
        w.open("server", &at, "one")
    });
    assert_eq!(accepted.unwrap().peer().member, "workstation");
    assert_eq!(dialled.unwrap().peer().member, "server");

    let at = address(&workstation);
    let s = server.clone();
    let (accepted, dialled) = meet(&workstation, &["server"], move || {
        s.open("workstation", &at, "two")
    });
    assert_eq!(accepted.unwrap().peer().member, "server");
    assert_eq!(dialled.unwrap().job(), "two");
}

#[test]
fn a_member_of_another_pool_is_refused_at_either_end() {
    let pool = Authority::new(1).unwrap();
    let other = Authority::new(1).unwrap();

    // This pool's member dials one of another pool, and refuses the certificate it answers
    // with. (A member of another pool dialling this one's is refused the same way, by itself:
    // the end that dials checks the other's certificate first.)
    let stranger = bound(&other, "server");
    let at = address(&stranger);
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (accepted, dialled) = meet(&stranger, &["laptop"], move || {
        laptop.open("server", &at, "j")
    });
    assert!(
        matches!(dialled, Err(LinkError::Refused(Refused::NotThePool(_)))),
        "{:?}",
        dialled.err()
    );
    assert!(accepted.is_err());

    // One that trusts this pool's authority, but presents another's certificate, is refused by
    // the end that answers.
    let server = bound(&pool, "server");
    let laptop = other.issue("laptop", 1).unwrap();
    let config = raw_client(
        &pool,
        &rustls::version::TLS13,
        Some((
            vec![CertificateDer::from_pem_slice(laptop.certificate.as_bytes()).unwrap()],
            PrivateKeyDer::from_pem_slice(laptop.key.as_bytes()).unwrap(),
        )),
    );
    let at = address(&server);
    let (accepted, dialled) = meet(&server, &["laptop"], move || raw_dial(config, &at));
    assert!(
        matches!(accepted, Err(LinkError::Refused(Refused::NotThePool(_)))),
        "{:?}",
        accepted.err()
    );
    assert!(dialled.is_err());
}

#[test]
fn a_member_that_is_not_the_one_expected_is_refused_at_either_end() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");

    // The answering end expects the workstation; the laptop dials.
    let at = address(&server);
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (accepted, dialled) = meet(&server, &["workstation"], move || {
        laptop.open("server", &at, "j")
    });
    match accepted {
        Err(LinkError::Refused(Refused::WrongMember { expected, named })) => {
            assert_eq!(expected, ["workstation"]);
            assert_eq!(named, ["laptop"]);
        }
        other => panic!("{:?}", other.err()),
    }
    assert!(
        matches!(dialled, Err(LinkError::RefusedBy(_))),
        "{:?}",
        dialled.err()
    );

    // The dialling end means the workstation, but the server answers.
    let at = address(&server);
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (accepted, dialled) = meet(&server, &["laptop"], move || {
        laptop.open("workstation", &at, "j")
    });
    match dialled {
        Err(LinkError::Refused(Refused::WrongMember { expected, named })) => {
            assert_eq!(expected, ["workstation"]);
            assert_eq!(named, ["server"]);
        }
        other => panic!("{:?}", other.err()),
    }
    assert!(accepted.is_err());
}

/// Credentials for `member` from a certificate the pool's authority signs naming every one of
/// `names`.
fn credentials_naming(pool: &Authority, member: &str, names: &[&str]) -> Credentials {
    use rcgen::{CertificateParams, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair};
    let issuer =
        Issuer::from_ca_cert_pem(pool.certificate(), KeyPair::from_pem(&pool.key()).unwrap())
            .unwrap();
    let mut params =
        CertificateParams::new(names.iter().map(|n| n.to_string()).collect::<Vec<_>>()).unwrap();
    params.is_ca = IsCa::ExplicitNoCa;
    params.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ServerAuth,
        ExtendedKeyUsagePurpose::ClientAuth,
    ];
    params.use_authority_key_identifier_extension = true;
    let key = KeyPair::generate().unwrap();
    let certificate = params.signed_by(&key, &issuer).unwrap().pem();
    Credentials::from_pem(
        member,
        pool.certificate(),
        &certificate,
        &key.serialize_pem(),
    )
    .unwrap()
}

#[test]
fn a_certificate_naming_two_expected_members_is_refused_and_one_naming_one_is_taken_as_it() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");

    // Signed by the pool's authority, naming both the workstation and the laptop: to an end that
    // expects both, it could stand for either, and is refused.
    let at = address(&server);
    let both = TlsLink::new(credentials_naming(
        &pool,
        "laptop",
        &["workstation", "laptop"],
    ))
    .unwrap();
    let (accepted, dialled) = meet(&server, &["workstation", "laptop"], move || {
        both.open("server", &at, "j")
    });
    match accepted {
        Err(LinkError::Refused(Refused::WrongMember { expected, named })) => {
            assert_eq!(expected, ["workstation", "laptop"]);
            assert_eq!(named, ["workstation", "laptop"]);
        }
        other => panic!("{:?}", other.err()),
    }
    assert!(dialled.is_err());

    // To an end that expects only the laptop, it names exactly one member expected, and is
    // taken as the laptop.
    let at = address(&server);
    let both = TlsLink::new(credentials_naming(
        &pool,
        "laptop",
        &["workstation", "laptop"],
    ))
    .unwrap();
    let (accepted, dialled) = meet(&server, &["laptop"], move || {
        both.open("server", &at, "j").map(|c| (c, both))
    });
    assert_eq!(accepted.unwrap().peer().member, "laptop");
    assert!(dialled.is_ok());
}

#[test]
fn accept_any_takes_any_member_of_the_pool_and_reports_it_but_not_one_naming_two() {
    let pool = Authority::new(1).unwrap();
    let coordinator = bound(&pool, "server");

    // A member nothing names in advance, with a certificate of the pool's: taken, and reported
    // as the member its certificate names, with that certificate's serial.
    let at = address(&coordinator);
    let rented = TlsLink::new(credentials(&pool, "rented")).unwrap();
    let serial = rented.credentials().identity().serial;
    let dialling = thread::spawn(move || {
        rented
            .open("server", &at, mag_by::CONTROL)
            .map(|c| (c, rented))
    });
    let accepted = coordinator.accept_any().unwrap();
    assert_eq!(accepted.peer().member, "rented");
    assert_eq!(accepted.peer().serial, serial);
    assert_eq!(accepted.job(), mag_by::CONTROL);
    assert!(dialling.join().unwrap().is_ok());

    // A certificate of the pool's naming two members could stand for either: refused.
    let at = address(&coordinator);
    let both = TlsLink::new(credentials_naming(&pool, "laptop", &["laptop", "rented"])).unwrap();
    let dialling = thread::spawn(move || both.open("server", &at, mag_by::CONTROL));
    match coordinator.accept_any() {
        Err(LinkError::Refused(Refused::NotOneMember { named })) => {
            assert_eq!(named, ["laptop", "rented"]);
        }
        other => panic!("{:?}", other.err()),
    }
    assert!(dialling.join().unwrap().is_err());

    // A member of another pool: refused as not the pool's.
    let other = Authority::new(1).unwrap();
    let laptop = other.issue("laptop", 1).unwrap();
    let config = raw_client(
        &pool,
        &rustls::version::TLS13,
        Some((
            vec![CertificateDer::from_pem_slice(laptop.certificate.as_bytes()).unwrap()],
            PrivateKeyDer::from_pem_slice(laptop.key.as_bytes()).unwrap(),
        )),
    );
    let at = address(&coordinator);
    let dialling = thread::spawn(move || raw_dial(config, &at));
    let accepted = coordinator.accept_any();
    assert!(
        matches!(accepted, Err(LinkError::Refused(Refused::NotThePool(_)))),
        "{:?}",
        accepted.err()
    );
    assert!(dialling.join().unwrap().is_err());
}

#[test]
fn a_peer_that_stalls_cannot_hold_the_opening_past_its_deadline() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server").with_opening(Duration::from_millis(300));
    let at = address(&server);
    // Before any certificate: the header of a handshake record of 16 KiB, then its body a byte
    // every 100 ms, which keeps each read within any per-read timeout, until the server gives it
    // up.
    let accepted = within(HUNG, move || {
        let (accepted, ()) = meet(&server, &["laptop"], move || {
            let mut sock = TcpStream::connect(&at).unwrap();
            sock.write_all(&[0x16, 0x03, 0x01, 0x40, 0x00]).unwrap();
            while sock.write_all(&[0]).is_ok() {
                thread::sleep(Duration::from_millis(100));
            }
        });
        accepted
    });
    match accepted {
        Err(LinkError::OpeningTimedOut { after, side }) => {
            assert_eq!((after, side), (Duration::from_millis(300), Side::Answering));
        }
        other => panic!("{:?}", other.err()),
    }
}

#[test]
fn a_peer_that_says_nothing_is_given_up_at_the_deadline() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server").with_opening(Duration::from_millis(300));
    let at = address(&server);
    // It leaves once it is given up, or after half the default deadline: the server would then say
    // that it left.
    let (given_up, wait) = std::sync::mpsc::channel::<()>();
    let silent = thread::spawn(move || {
        let _sock = TcpStream::connect(&at).unwrap();
        let _ = wait.recv_timeout(Duration::from_secs(5));
    });
    let accepted = server.accept(&["laptop"]);
    drop(given_up);
    let err = accepted.err().unwrap();
    assert!(
        matches!(
            err,
            LinkError::OpeningTimedOut {
                side: Side::Answering,
                ..
            }
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "the channel did not open within 0.3 s, while answering"
    );
    silent.join().unwrap();
}

#[test]
fn a_dialler_whose_peer_says_nothing_is_given_up_at_the_deadline() {
    let pool = Authority::new(1).unwrap();
    let laptop = TlsLink::new(credentials(&pool, "laptop"))
        .unwrap()
        .with_opening(Duration::from_millis(300));
    // A peer that takes the connection and says nothing: the handshake waits for its answer. It
    // leaves once it is given up, or after half the default deadline: the laptop would then say
    // that it left.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = silent.local_addr().unwrap().to_string();
    let (given_up, wait) = std::sync::mpsc::channel::<()>();
    let holding = thread::spawn(move || {
        let (_sock, _) = silent.accept().unwrap();
        let _ = wait.recv_timeout(Duration::from_secs(5));
    });
    let started = Instant::now();
    let err = laptop.open("server", &at, "j").err().unwrap();
    let took = started.elapsed();
    drop(given_up);
    match &err {
        LinkError::OpeningTimedOut { after, side } => {
            assert_eq!(
                (*after, *side),
                (Duration::from_millis(300), Side::Dialling)
            );
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        err.to_string(),
        "the channel did not open within 0.3 s, while dialling"
    );
    assert!(took >= Duration::from_millis(250), "{took:?}");
    holding.join().unwrap();
}

#[test]
fn peers_that_connect_and_say_nothing_do_not_delay_a_member_s_opening() {
    let pool = Authority::new(1).unwrap();
    // Each opening given longer than this test waits: taken one at a time, five silent peers would
    // hold the next opening until the laptop gave it up.
    let server = Arc::new(bound(&pool, "server").with_opening(5 * HUNG));
    let at = address(&server);
    let _silent: Vec<TcpStream> = (0..5).map(|_| TcpStream::connect(&at).unwrap()).collect();

    // `accept_any`, as the coordinator takes its members, and `accept`, each behind the five.
    for any in [true, false] {
        let s = server.clone();
        let accepting = thread::spawn(move || {
            if any {
                s.accept_any()
            } else {
                s.accept(&["laptop"])
            }
        });
        let laptop = TlsLink::new(credentials(&pool, "laptop"))
            .unwrap()
            .with_opening(HUNG);
        let dialled = laptop.open("server", &at, mag_by::CONTROL);
        assert_eq!(dialled.unwrap().peer().member, "server");
        assert_eq!(accepting.join().unwrap().unwrap().peer().member, "laptop");
    }
}

#[test]
fn past_its_limit_an_answering_end_closes_new_connections_at_once() {
    let pool = Authority::new(1).unwrap();
    let server = Arc::new(
        bound(&pool, "server")
            .with_opening(5 * HUNG)
            .with_answering(2),
    );
    let at = address(&server);
    let (taken_tx, taken) = std::sync::mpsc::channel();
    let s = server.clone();
    thread::spawn(
        move || {
            while taken_tx.send(s.accept(&["laptop"])).is_ok() {}
        },
    );
    // Two peers that say nothing are held while they open, up to the limit.
    let silent: Vec<TcpStream> = (0..2).map(|_| TcpStream::connect(&at).unwrap()).collect();
    // A third is closed at once, not held until a deadline longer than this test waits.
    let mut third = TcpStream::connect(&at).unwrap();
    third.set_read_timeout(Some(HUNG)).unwrap();
    match third.read(&mut [0; 1]) {
        Ok(0) => {}
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
        other => panic!("{other:?}"),
    }
    // The two are still held.
    for mut held in &silent {
        held.set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let e = held.read(&mut [0; 1]).unwrap_err();
        assert!(
            matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ),
            "{e:?}"
        );
    }
    // One goes: its failure is returned, and its place is free for a member.
    let mut silent = silent;
    drop(silent.remove(0));
    match taken.recv_timeout(HUNG).unwrap() {
        Err(LinkError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::UnexpectedEof),
        other => panic!("{:?}", other.err()),
    }
    let laptop = TlsLink::new(credentials(&pool, "laptop"))
        .unwrap()
        .with_opening(HUNG);
    assert_eq!(
        laptop.open("server", &at, "j").unwrap().peer().member,
        "server"
    );
    let accepted = taken.recv_timeout(HUNG).unwrap();
    assert_eq!(accepted.unwrap().peer().member, "laptop");
}

#[test]
fn an_opening_no_caller_takes_by_its_deadline_is_given_up_and_a_refusal_comes_first() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server").with_opening(Duration::from_millis(300));
    let at = address(&server);
    // The first accept starts the thread that takes connections.
    let a = at.clone();
    let (accepted, ()) = meet(&server, &["laptop"], move || {
        drop(TcpStream::connect(&a).unwrap());
    });
    assert!(accepted.is_err());

    // A member's opening goes as far as it can with no caller, then waits past its deadline. One
    // that dialled so late, the machine holding it, that its deadline had not passed is taken,
    // and is not the one meant: it is dialled again, and waited for longer.
    at_some_scale(Duration::from_millis(600), |wait| {
        let laptop = TlsLink::new(credentials(&pool, "laptop"))
            .unwrap()
            .with_opening(HUNG);
        let a = at.clone();
        let dialling = thread::spawn(move || laptop.open("server", &a, "j"));
        thread::sleep(wait);
        let accepted = server.accept(&["laptop"]);
        let dialled = dialling.join().unwrap();
        match accepted {
            Err(LinkError::OpeningTimedOut { after, side }) => {
                assert_eq!((after, side), (Duration::from_millis(300), Side::Answering));
                assert!(dialled.is_err());
                Some(())
            }
            Ok(_) => None,
            Err(e) => panic!("{e:?}"),
        }
    });

    // A member not expected, whose opening is not one: refused as that member, as before.
    let laptop = pool.issue("laptop", 1).unwrap();
    let config = raw_client(
        &pool,
        &rustls::version::TLS13,
        Some((
            vec![CertificateDer::from_pem_slice(laptop.certificate.as_bytes()).unwrap()],
            PrivateKeyDer::from_pem_slice(laptop.key.as_bytes()).unwrap(),
        )),
    );
    let (accepted, dialled) = meet(&server, &["workstation"], move || raw_dial(config, &at));
    match accepted {
        Err(LinkError::Refused(Refused::WrongMember { expected, named })) => {
            assert_eq!(
                (expected, named),
                (vec!["workstation".into()], vec!["laptop".into()])
            );
        }
        other => panic!("{:?}", other.err()),
    }
    assert!(dialled.is_err());
}

#[test]
fn an_answering_end_dropped_frees_its_address_and_takes_new_settings_after_an_accept() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let at = address(&server);
    let (accepted, ()) = meet(&server, &["laptop"], move || {
        drop(TcpStream::connect(&at).unwrap());
    });
    assert!(accepted.is_err());

    // The opening's deadline set after an accept is the one the next connection is given.
    let server = server.with_opening(Duration::from_millis(300));
    let at = address(&server);
    // The peer leaves after half the default one, and the server would then say that it left.
    let silent = TcpStream::connect(&at).unwrap();
    let (given_up, wait) = std::sync::mpsc::channel::<()>();
    let leaving = thread::spawn(move || {
        let _ = wait.recv_timeout(Duration::from_secs(5));
        drop(silent);
    });
    match server.accept(&["laptop"]) {
        Err(LinkError::OpeningTimedOut { after, side }) => {
            assert_eq!((after, side), (Duration::from_millis(300), Side::Answering));
        }
        other => panic!("{:?}", other.err()),
    }
    drop(given_up);
    leaving.join().unwrap();

    // Dropped, the end holds its address no longer, though a thread of its took connections.
    let at = server.local_addr().unwrap();
    drop(server);
    std::net::TcpListener::bind(at).unwrap();
}

#[test]
fn an_opening_dropped_or_refused_is_not_said_to_have_timed_out() {
    use std::io::ErrorKind;
    let pool = Authority::new(1).unwrap();
    let laptop = TlsLink::new(credentials(&pool, "laptop"))
        .unwrap()
        .with_opening(HUNG);
    // Nothing listens: the dial is refused at once.
    let closed = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .to_string();
    match laptop.open("server", &closed, "j") {
        Err(LinkError::Io(e)) => assert_eq!(e.kind(), ErrorKind::ConnectionRefused),
        other => panic!("{:?}", other.err()),
    }
    // The answering end takes the connection and drops it before the handshake: the stream
    // ends, or is reset when the dialler's first words came before the drop and were unread.
    let dropping = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = dropping.local_addr().unwrap().to_string();
    let dropped = thread::spawn(move || drop(dropping.accept().unwrap()));
    match laptop.open("server", &at, "j") {
        Err(LinkError::Io(e)) => assert!(
            matches!(
                e.kind(),
                ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset
            ),
            "{e:?}"
        ),
        other => panic!("{:?}", other.err()),
    }
    dropped.join().unwrap();
    // The dialling end connects and drops the connection before the handshake.
    let server = bound(&pool, "server").with_opening(HUNG);
    let at = address(&server);
    let (accepted, ()) = meet(&server, &["laptop"], move || {
        drop(TcpStream::connect(&at).unwrap());
    });
    match accepted {
        Err(LinkError::Io(e)) => assert_eq!(e.kind(), ErrorKind::UnexpectedEof),
        other => panic!("{:?}", other.err()),
    }
}

#[test]
fn an_open_channel_is_not_bounded_by_the_opening_s_deadline() {
    let pool = Authority::new(1).unwrap();
    // Opened within the shortest deadline this machine keeps to now.
    let (opening, mut on_server, mut on_laptop, _links) =
        at_some_scale(Duration::from_millis(200), |opening| {
            let server = bound(&pool, "server").with_opening(opening);
            let laptop = TlsLink::new(credentials(&pool, "laptop"))
                .unwrap()
                .with_opening(opening);
            let at = address(&server);
            let (accepted, dialled) = meet(&server, &["laptop"], move || {
                laptop.open("server", &at, "j").map(|c| (c, laptop))
            });
            let (on_laptop, laptop) = dialled.ok()?;
            Some((opening, accepted.ok()?, on_laptop, (server, laptop)))
        });
    // A word still goes each way, said well past both deadlines to an end that waited all along.
    let back = TakeBack::Member {
        member: "laptop".into(),
        deadline_seconds: 2.0,
    };
    let said_late = |says: &mut mag_mar::TlsChannel, waits: &mut mag_mar::TlsChannel| {
        thread::scope(|s| {
            let heard = s.spawn(|| waits.recv_word::<TakeBack>());
            thread::sleep(opening * 5 / 2);
            says.send_word(&back).unwrap();
            assert_eq!(heard.join().unwrap().unwrap(), back);
        });
    };
    said_late(&mut on_server, &mut on_laptop);
    said_late(&mut on_laptop, &mut on_server);
}

#[test]
fn a_certificate_signed_by_a_member_is_refused() {
    // A member's certificate cannot sign another: the laptop's key signs one naming the
    // workstation, presented with the laptop's certificate as the step between.
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = pool.issue("laptop", 1).unwrap();
    let key = rcgen::KeyPair::from_pem(&laptop.key).unwrap();
    let as_issuer = rcgen::Issuer::from_ca_cert_pem(&laptop.certificate, key).unwrap();
    let mut params = rcgen::CertificateParams::new(vec!["workstation".to_string()]).unwrap();
    params.extended_key_usages = vec![
        rcgen::ExtendedKeyUsagePurpose::ServerAuth,
        rcgen::ExtendedKeyUsagePurpose::ClientAuth,
    ];
    let forged_key = rcgen::KeyPair::generate().unwrap();
    let forged = params.signed_by(&forged_key, &as_issuer).unwrap();

    // Not as credentials ...
    assert!(matches!(
        Credentials::from_pem(
            "workstation",
            pool.certificate(),
            &forged.pem(),
            &forged_key.serialize_pem()
        ),
        Err(LinkError::Credentials(_))
    ));
    // ... and not on a link, with the laptop's certificate presented beside it.
    let config = raw_client(
        &pool,
        &rustls::version::TLS13,
        Some((
            vec![
                forged.der().clone(),
                CertificateDer::from_pem_slice(laptop.certificate.as_bytes()).unwrap(),
            ],
            PrivateKeyDer::from_pem_slice(forged_key.serialize_pem().as_bytes()).unwrap(),
        )),
    );
    let at = address(&server);
    let (accepted, _) = meet(&server, &["workstation"], move || raw_dial(config, &at));
    assert!(
        matches!(accepted, Err(LinkError::Refused(Refused::NotThePool(_)))),
        "{:?}",
        accepted.err()
    );
}

/// A TLS client outside the link, to present what a member would not.
fn raw_client(
    pool: &Authority,
    version: &'static rustls::SupportedProtocolVersion,
    auth: Option<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>)>,
) -> rustls::ClientConfig {
    let mut roots = rustls::RootCertStore::empty();
    roots
        .add(CertificateDer::from_pem_slice(pool.certificate().as_bytes()).unwrap())
        .unwrap();
    let builder = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_protocol_versions(&[version])
    .unwrap()
    .with_root_certificates(roots);
    match auth {
        Some((chain, key)) => builder.with_client_auth_cert(chain, key).unwrap(),
        None => builder.with_no_client_auth(),
    }
}

/// Dials `at` as the server with `config`, says something, and waits for the answer.
fn raw_dial(config: rustls::ClientConfig, at: &str) -> std::io::Result<()> {
    let conn =
        rustls::ClientConnection::new(Arc::new(config), ServerName::try_from("server").unwrap())
            .unwrap();
    let mut stream = rustls::StreamOwned::new(conn, TcpStream::connect(at)?);
    stream.write_all(&[0; 12])?;
    let mut answer = [0; 1];
    stream.read_exact(&mut answer)
}

#[test]
fn a_dialler_with_no_certificate_is_refused() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let config = raw_client(&pool, &rustls::version::TLS13, None);
    let at = address(&server);
    let (accepted, dialled) = meet(&server, &["laptop"], move || raw_dial(config, &at));
    assert!(
        matches!(accepted, Err(LinkError::Refused(Refused::NoCertificate))),
        "{:?}",
        accepted.err()
    );
    assert!(dialled.is_err());
}

#[test]
fn a_dialler_below_tls_1_3_is_refused() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = pool.issue("laptop", 1).unwrap();
    let config = raw_client(
        &pool,
        &rustls::version::TLS12,
        Some((
            vec![CertificateDer::from_pem_slice(laptop.certificate.as_bytes()).unwrap()],
            PrivateKeyDer::from_pem_slice(laptop.key.as_bytes()).unwrap(),
        )),
    );
    let at = address(&server);
    let (accepted, dialled) = meet(&server, &["laptop"], move || raw_dial(config, &at));
    assert!(
        matches!(accepted, Err(LinkError::Refused(Refused::Protocol(_)))),
        "{:?}",
        accepted.err()
    );
    assert!(dialled.is_err());
}

#[test]
fn a_name_a_certificate_cannot_carry_exactly_is_refused_before_dialling() {
    let pool = Authority::new(1).unwrap();
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    for name in ["Server", "server_1", "192.0.2.1", ""] {
        assert!(
            matches!(laptop.open(name, "127.0.0.1:1", "j"), Err(LinkError::Name(n)) if n == name),
            "{name}"
        );
        assert!(
            matches!(pool.issue(name, 1), Err(LinkError::Name(_))),
            "{name}"
        );
    }
}

/// Every name `mag-by`'s rule takes for a member, rustls reads as a DNS name, and a certificate
/// carries it and gives it back as itself; and the names a certificate would carry other than
/// as written, or as an address, it refuses. (rustls also reads `_` in a name; the rule, as DNS
/// host names are, is stricter.)
#[test]
fn the_member_name_rule_is_what_a_certificate_carries() {
    let pool = Authority::new(1).unwrap();
    let long = "a".repeat(63);
    let longer = "a".repeat(64);
    let taken = [
        "workstation",
        "gpu-1",
        "a",
        "7a",
        "x.7.y",
        "box.lab",
        "x9.y-8.z",
        &*long,
    ];
    for name in taken {
        assert!(mag_by::is_member_name(name), "{name:?}");
        assert!(
            matches!(ServerName::try_from(name), Ok(ServerName::DnsName(_))),
            "{name:?}: rustls does not read it as a DNS name"
        );
        assert_eq!(pool.issue(name, 1).unwrap().member, name);
    }
    let refused = [
        "",
        "Workstation",
        "-gpu",
        "gpu-",
        "box..lab",
        "box.",
        ".box",
        "7",
        "42",
        "box.42",
        "1.2.3",
        "1.2.3.4",
        "01.2.3.4",
        "::1",
        "café",
        "gpu_1",
        &*longer,
    ];
    for name in refused {
        assert!(!mag_by::is_member_name(name), "{name:?}");
        assert!(
            matches!(pool.issue(name, 1), Err(LinkError::Name(_))),
            "{name:?}"
        );
    }
}

#[test]
fn each_job_has_its_own_channel_and_none_hears_another() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = Arc::new(TlsLink::new(credentials(&pool, "laptop")).unwrap());
    let at = address(&server);
    let l = laptop.clone();
    let dialling = thread::spawn(move || {
        let a = l.open("server", &at, "job-a").unwrap();
        let b = l.open("server", &at, "job-b").unwrap();
        (a, b)
    });
    let first = server.accept(&["laptop"]).unwrap();
    let second = server.accept(&["laptop"]).unwrap();
    let (mut la, mut lb) = dialling.join().unwrap();
    let (mut sa, mut sb) = if first.job() == "job-a" {
        (first, second)
    } else {
        (second, first)
    };
    assert_eq!((sa.job(), sb.job()), ("job-a", "job-b"));

    // Interleaved, each word arrives on its own job's channel only, in order.
    for step in 0..3u64 {
        let word = |job: &str| Tensor {
            from: job.into(),
            to: None,
            step,
            arrangement: 0,
            dtype: Dtype::U8,
            shape: vec![1],
            bytes: 1,
        };
        lb.send_tensor(&word("b"), b"b").unwrap();
        la.send_tensor(&word("a"), b"a").unwrap();
        for (ch, job) in [(&mut sa, "a"), (&mut sb, "b")] {
            let t = ch.recv_tensor().unwrap();
            assert_eq!((t.from.as_str(), t.step), (job, step));
            let mut byte = [0];
            ch.read_body(&mut byte).unwrap();
            assert_eq!(byte, [job.as_bytes()[0]]);
        }
    }

    // One job's channel closing leaves the other's open.
    la.close().unwrap();
    assert!(matches!(sa.recv(), Err(LinkError::Closed)));
    sb.send(b"{}", b"").unwrap();
    assert_eq!(lb.recv().unwrap().header, b"{}");
    // And one dropped without closing is found cut short, not closed.
    drop(lb);
    assert!(matches!(sb.recv(), Err(LinkError::Truncated)));
}

#[test]
fn a_large_tensor_arrives_byte_for_byte_and_its_rate_is_measured() {
    const BYTES: usize = 64 << 20;
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let at = address(&server);
    let sent: Vec<u8> = (0..BYTES).map(|i| (i * 31 + i / 4093) as u8).collect();
    let tensor = Tensor {
        from: "b0".into(),
        to: Some("b1".into()),
        step: 0,
        arrangement: 0,
        dtype: Dtype::F32,
        shape: vec![(BYTES / 4) as u64],
        bytes: BYTES as u64,
    };
    let (word, data) = (tensor.clone(), sent.clone());
    let sending = thread::spawn(move || {
        let mut ch = laptop.open("server", &at, "label").unwrap();
        ch.send_tensor(&word, &data).unwrap();
        // A body that is not the tensor's length is not sent.
        assert!(matches!(
            ch.send_tensor(&word, &data[1..]),
            Err(LinkError::Body { expected, found }) if expected == BYTES as u64
                && found == BYTES as u64 - 1
        ));
        let rate = ch.rate();
        ch.close().unwrap();
        (rate, laptop.rate("server"))
    });
    let mut ch = server.accept(&["laptop"]).unwrap();
    assert_eq!(ch.recv_tensor().unwrap(), tensor);
    let mut got = vec![0; BYTES];
    ch.read_body(&mut got).unwrap();
    assert!(got == sent, "the tensor's bytes differ");
    assert!(matches!(ch.recv(), Err(LinkError::Closed)));

    let (sent_rate, link_rate) = sending.join().unwrap();
    assert_eq!(sent_rate.sent.bytes, BYTES as u64);
    assert_eq!(link_rate, Some(sent_rate));
    assert!(sent_rate.sent.bytes_per_second().is_some());
    let received = ch.rate().received;
    assert_eq!(received.bytes, BYTES as u64);
    assert!(received.bytes_per_second().unwrap() > 0.0);
    assert_eq!(server.rate("laptop"), Some(ch.rate()));
    assert_eq!(server.rate("workstation"), None);
}

#[test]
fn a_certificate_issued_again_has_a_new_serial_and_the_link_reports_it() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let mut serials = Vec::new();
    for _ in 0..2 {
        let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
        let issued = laptop.credentials().identity().serial;
        let at = address(&server);
        let (accepted, _) = meet(&server, &["laptop"], move || {
            laptop.open("server", &at, "j")
        });
        let seen = accepted.unwrap().peer().clone();
        assert_eq!(seen.serial, issued);
        assert_eq!(seen.serial_hex().len(), 32);
        serials.push(seen.serial);
    }
    assert_ne!(serials[0], serials[1]);
}

#[test]
fn credentials_come_from_a_start_file_and_must_be_the_authoritys_and_name_the_member() {
    let pool = Authority::new(1).unwrap();
    let issued = pool.issue("server", 1).unwrap();
    let dir = std::env::temp_dir().join(format!("mag-mar-start-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cert, key) = (dir.join("server.pem"), dir.join("server.key"));
    std::fs::write(&cert, &issued.certificate).unwrap();
    write_key(&key, &issued.key);

    let mut start = Start::from_json(include_str!("../../mag-by/starts/example.json")).unwrap();
    // The example's authority is another pool's: this member's certificate is not its.
    start.certificate_file = cert.to_str().unwrap().into();
    start.key_file = key.to_str().unwrap().into();
    assert!(matches!(
        Credentials::from_start(&start),
        Err(LinkError::Credentials(_))
    ));
    start.authority = pool.certificate().into();
    let c = Credentials::from_start(&start).unwrap();
    assert_eq!(c.identity().member, "server");
    assert_eq!(c.identity().serial, issued.serial);

    // A certificate for another member.
    start.member = "laptop".into();
    assert!(matches!(
        Credentials::from_start(&start),
        Err(LinkError::Credentials(_))
    ));
    start.key_file = dir.join("missing.key").to_str().unwrap().into();
    assert!(matches!(
        Credentials::from_start(&start),
        Err(LinkError::Credentials(_))
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn both_ends_send_64_mib_at_once_on_one_channel_and_neither_waits_on_the_other() {
    const BYTES: usize = 64 << 20;
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (on_server, on_laptop) = channel(&server, laptop);
    let ok = within(Duration::from_secs(120), move || {
        // Each end splits its channel: the sending half on a thread of its own, the receiving
        // half here. Both start sending at the same moment, each a body far larger than the
        // sockets' buffers, before either reads.
        let start = Arc::new(Barrier::new(2));
        let ends = [(on_server, 0), (on_laptop, 1)].map(|(channel, seed)| {
            let start = start.clone();
            thread::spawn(move || {
                let (mut sending, mut receiving) = channel.split();
                let sender = thread::spawn(move || {
                    let body = pattern(BYTES, seed);
                    start.wait();
                    sending.send(b"{}", &body).unwrap();
                    sending
                });
                let incoming = receiving.recv().unwrap();
                assert_eq!(incoming.body, BYTES as u64);
                let mut got = vec![0; BYTES];
                receiving.read_body(&mut got).unwrap();
                let sending = sender.join().unwrap();
                (got, sending.rate(), receiving.rate())
            })
        });
        let [server_end, laptop_end] = ends.map(|end| end.join().unwrap());
        // Each received the other's body byte for byte, and each half measured its own way.
        assert!(
            server_end.0 == pattern(BYTES, 1),
            "the laptop's body differs"
        );
        assert!(
            laptop_end.0 == pattern(BYTES, 0),
            "the server's body differs"
        );
        for (_, sent, received) in [&server_end, &laptop_end] {
            assert_eq!((sent.sent.bytes, sent.received.bytes), (BYTES as u64, 0));
            assert_eq!(
                (received.sent.bytes, received.received.bytes),
                (0, BYTES as u64)
            );
        }
        true
    });
    assert!(ok);
    let both = server.rate("laptop").unwrap();
    assert_eq!(
        (both.sent.bytes, both.received.bytes),
        (BYTES as u64, BYTES as u64)
    );
}

#[test]
fn a_whole_channel_still_takes_turns_and_its_halves_close_as_it_did() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (mut on_server, on_laptop) = channel(&server, laptop);
    let (mut sending, mut receiving) = on_laptop.split();
    assert_eq!(
        (sending.peer().member.as_str(), receiving.job()),
        ("server", "j")
    );
    sending.send(b"[1]", b"").unwrap();
    assert_eq!(on_server.recv().unwrap().header, b"[1]");
    on_server.send(b"[2]", b"ab").unwrap();
    let incoming = receiving.recv().unwrap();
    let mut body = [0; 2];
    receiving.read_body(&mut body).unwrap();
    assert_eq!((incoming.header.as_slice(), &body), (&b"[2]"[..], b"ab"));

    // Closing the sending half closes the laptop's way; the server's way stays open until the
    // server closes it.
    sending.close().unwrap();
    assert!(matches!(on_server.recv(), Err(LinkError::Closed)));
    on_server.send(b"[3]", b"").unwrap();
    assert_eq!(receiving.recv().unwrap().header, b"[3]");
    on_server.close().unwrap();
    assert!(matches!(receiving.recv(), Err(LinkError::Closed)));
}

#[test]
fn a_sending_half_dropped_unclosed_is_found_cut_short_while_its_receiving_half_lives() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (mut on_server, on_laptop) = channel(&server, laptop);
    let (sending, mut receiving) = on_laptop.split();
    drop(sending);
    let found = within(HUNG, move || {
        let found = on_server.recv();
        on_server.send(b"[1]", b"").map(|()| found)
    });
    assert!(matches!(found, Ok(Err(LinkError::Truncated))), "{found:?}");
    assert_eq!(receiving.recv().unwrap().header, b"[1]");
}

#[test]
fn a_peer_that_goes_silent_is_given_up_and_a_send_waiting_on_it_ends_too() {
    // Within 1.5 s of the receive, one time in five at the worst: the machine may hold it longer.
    let mut took = Vec::new();
    let soon = (0..5).any(|_| {
        took.push(given_up_for_its_silence());
        took[took.len() - 1] < Duration::from_millis(1500)
    });
    assert!(soon, "{took:?}");
}

/// How long after a receive began on a channel with 300 ms of silence allowed it was given up.
fn given_up_for_its_silence() -> Duration {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server").with_silence(Some(Duration::from_millis(300)));
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    // The laptop holds its end open and does nothing with it: neither reads nor sends.
    let (on_server, _stopped) = channel(&server, laptop);
    let (mut sending, mut receiving) = on_server.split();
    let (received, sent, took) = within(HUNG, move || {
        // A body far larger than the sockets' buffers, which the laptop never reads, so the send
        // waits; and a receive, which waits for a word the laptop never sends.
        let sender = thread::spawn(move || sending.send(b"{}", &vec![7; 64 << 20]));
        let started = Instant::now();
        let received = receiving.recv();
        let took = started.elapsed();
        (received, sender.join().unwrap(), took)
    });
    assert!(
        matches!(received, Err(LinkError::Silent { after }) if after == Duration::from_millis(300)),
        "{received:?}"
    );
    assert!(took >= Duration::from_millis(250), "{took:?}");
    // The channel was ended both ways, so the send that waited on the same peer ended with it.
    assert!(matches!(sent, Err(LinkError::Silent { .. })), "{sent:?}");
    took
}

#[test]
fn a_silence_allowed_on_an_open_channel_ends_it_both_ways_as_one_allowed_from_its_opening() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (on_server, _stopped) = channel(&server, laptop);
    let (mut sending, mut receiving) = on_server.split();
    // Opened with none; then 300 ms allowed, with a send waiting on the laptop, which reads
    // nothing.
    let (received, sent) = within(HUNG, move || {
        let sender = thread::spawn(move || sending.send(b"{}", &vec![7; 64 << 20]));
        thread::sleep(Duration::from_millis(200));
        receiving
            .end_after_silence(Duration::from_millis(300))
            .unwrap();
        (receiving.recv(), sender.join().unwrap())
    });
    assert!(
        matches!(received, Err(LinkError::Silent { after }) if after == Duration::from_millis(300)),
        "{received:?}"
    );
    assert!(matches!(sent, Err(LinkError::Silent { .. })), "{sent:?}");
}

#[test]
fn silence_is_counted_from_the_last_bytes_received_not_from_the_receive() {
    let pool = Authority::new(1).unwrap();
    // A message every quarter of the silence allowed, for three times as long in all, each part of
    // the last one's body arriving within it. A machine that holds the laptop still for longer
    // than the silence makes one, so it is tried at longer ones: a silence counted from the
    // receive, or from the opening, would end the channel at every one.
    let (mut receiving, _ends) = at_some_scale(Duration::from_millis(400), |silence| {
        let server = bound(&pool, "server").with_silence(Some(silence));
        let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
        let (on_server, mut on_laptop) = channel(&server, laptop);
        let (sending, mut receiving) = on_server.split();
        let speaking = thread::spawn(move || {
            for i in 0..12u8 {
                thread::sleep(silence / 4);
                if on_laptop.send(b"{}", &[i]).is_err() {
                    break;
                }
            }
            on_laptop
        });
        let mut heard = |i: u8| {
            let incoming = receiving.recv()?;
            let mut body = [0; 1];
            assert_eq!(incoming.body, 1);
            receiving.read_body(&mut body)?;
            assert_eq!(body, [i]);
            Ok(())
        };
        let all = (0..12).try_for_each(&mut heard);
        let on_laptop = speaking.join().unwrap();
        match all {
            Ok(()) => Some((receiving, (sending, on_laptop))),
            Err(LinkError::Silent { .. }) => None,
            Err(e) => panic!("{e:?}"),
        }
    });
    // Then nothing, and the silence allowed runs out.
    assert!(matches!(receiving.recv(), Err(LinkError::Silent { .. })));
}

#[test]
fn a_peer_that_goes_away_without_closing_ends_a_receive_and_a_send_waiting_on_it() {
    let pool = Authority::new(1).unwrap();
    let server = bound(&pool, "server");
    let laptop = TlsLink::new(credentials(&pool, "laptop")).unwrap();
    let (on_server, on_laptop) = channel(&server, laptop);
    let (mut sending, mut receiving) = on_server.split();
    let (received, sent) = within(HUNG, move || {
        let sender = thread::spawn(move || sending.send(b"{}", &vec![7; 64 << 20]));
        let receiver = thread::spawn(move || receiving.recv());
        // Once the server is waiting both ways, the laptop's end goes, with bytes unread: its
        // socket is reset, as when a program is killed, and no close is said.
        thread::sleep(Duration::from_millis(300));
        drop(on_laptop);
        (receiver.join().unwrap(), sender.join().unwrap())
    });
    assert!(
        matches!(received, Err(LinkError::Truncated | LinkError::Lost(_))),
        "{received:?}"
    );
    assert!(matches!(sent, Err(LinkError::Lost(_))), "{sent:?}");
}

#[test]
fn a_live_peer_that_reads_nothing_for_longer_than_keepalive_s_limit_keeps_its_channel() {
    const BYTES: usize = 64 << 20;
    let pool = Authority::new(1).unwrap();
    let quick = mag_mar::Keepalive {
        idle: Duration::from_secs(1),
        interval: Duration::from_secs(1),
        probes: 1,
    };
    let server = bound(&pool, "server").with_keepalive(Some(quick));
    let laptop = TlsLink::new(credentials(&pool, "laptop"))
        .unwrap()
        .with_keepalive(Some(quick));
    let (mut on_server, mut on_laptop) = channel(&server, laptop);
    let got = within(HUNG, move || {
        let sender = thread::spawn(move || on_server.send(b"{}", &pattern(BYTES, 3)));
        // The laptop is busy for twice keepalive's limit before it reads: the server's send
        // waits on a full window all that time, and the channel holds.
        thread::sleep(quick.limit() * 2);
        let incoming = on_laptop.recv().unwrap();
        let mut got = vec![0; incoming.body as usize];
        on_laptop.read_body(&mut got).unwrap();
        sender.join().unwrap().map(|()| got)
    });
    assert!(got.unwrap() == pattern(BYTES, 3), "the body differs");
}

#[test]
fn dialling_an_address_that_drops_packets_gives_up_at_the_opening_s_deadline() {
    let pool = Authority::new(1).unwrap();
    let laptop = TlsLink::new(credentials(&pool, "laptop"))
        .unwrap()
        .with_opening(Duration::from_millis(400));
    // An address of the documentation range, which no one answers and most networks drop. The
    // system's own deadline is minutes away.
    let (dialled, took) = within(Duration::from_secs(60), move || {
        let started = Instant::now();
        let dialled = laptop.open("server", "192.0.2.1:7340", "j");
        (dialled.map(|_| ()), started.elapsed())
    });
    match dialled {
        // Dropped: given up at the deadline, not at the system's own, minutes later.
        Err(LinkError::OpeningTimedOut { after, side }) => {
            assert_eq!((after, side), (Duration::from_millis(400), Side::Dialling));
            assert!(took >= Duration::from_millis(350), "{took:?}");
        }
        // A machine with no route there is told so at once.
        Err(LinkError::Io(_)) => {}
        other => panic!("{other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn a_key_file_its_group_or_others_can_reach_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let pool = Authority::new(1).unwrap();
    let issued = pool.issue("server", 1).unwrap();
    let dir = std::env::temp_dir().join(format!("mag-mar-key-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cert, key) = (dir.join("server.pem"), dir.join("server.key"));
    std::fs::write(&cert, &issued.certificate).unwrap();
    write_key(&key, &issued.key);
    let mut start = Start::from_json(include_str!("../../mag-by/starts/example.json")).unwrap();
    start.authority = pool.certificate().into();
    start.certificate_file = cert.to_str().unwrap().into();
    start.key_file = key.to_str().unwrap().into();

    // Its owner's alone, as `certs` writes it: taken.
    for mode in [0o600, 0o400, 0o700] {
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(mode)).unwrap();
        assert!(Credentials::from_start(&start).is_ok(), "{mode:o}");
    }
    // Readable, writable or runnable by its group or by others: refused, with its mode.
    for mode in [0o640, 0o604, 0o644, 0o620, 0o602, 0o610, 0o601, 0o660] {
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(mode)).unwrap();
        match Credentials::from_start(&start) {
            Err(LinkError::KeyExposed { path, mode: found }) => {
                assert_eq!((path.as_str(), found), (start.key_file.as_str(), mode));
            }
            other => panic!("{mode:o}: {other:?}"),
        }
    }
    // The certificate is public: its mode is not checked.
    std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::fs::set_permissions(&cert, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(Credentials::from_start(&start).is_ok());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A certificate the pool's authority signs for `member`, valid until `until` seconds after
/// the Unix epoch, and its key, in PEM.
fn issued_until(pool: &Authority, member: &str, until: u64) -> (String, String) {
    use rcgen::{CertificateParams, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair};
    let issuer =
        Issuer::from_ca_cert_pem(pool.certificate(), KeyPair::from_pem(&pool.key()).unwrap())
            .unwrap();
    let mut params = CertificateParams::new(vec![member.to_string()]).unwrap();
    params.is_ca = IsCa::ExplicitNoCa;
    params.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ServerAuth,
        ExtendedKeyUsagePurpose::ClientAuth,
    ];
    params.use_authority_key_identifier_extension = true;
    params.not_before = time::OffsetDateTime::from_unix_timestamp(until as i64 - 3600).unwrap();
    params.not_after = time::OffsetDateTime::from_unix_timestamp(until as i64).unwrap();
    let key = KeyPair::generate().unwrap();
    (
        params.signed_by(&key, &issuer).unwrap().pem(),
        key.serialize_pem(),
    )
}

#[test]
fn a_certificate_past_its_end_is_refused_and_a_channel_open_when_it_ends_carries_on() {
    let pool = Authority::new(1).unwrap();
    let now = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    };

    // A certificate that has ended is not taken as credentials: the member cannot start on it.
    let (ended, key) = issued_until(&pool, "laptop", now() - 60);
    assert!(matches!(
        Credentials::from_pem("laptop", pool.certificate(), &ended, &key),
        Err(LinkError::Credentials(why)) if why.contains("Expired")
    ));

    // One that ends in two seconds opens a channel now; or, on a machine that took longer than
    // that to open it, one that ends in four, and so on.
    let server = bound(&pool, "server");
    let (until, laptop, mut on_server, mut on_laptop) =
        at_some_scale(Duration::from_secs(2), |lives| {
            let until = now() + lives.as_secs();
            let (certificate, key) = issued_until(&pool, "laptop", until);
            let credentials =
                Credentials::from_pem("laptop", pool.certificate(), &certificate, &key);
            let Ok(credentials) = credentials else {
                assert!(now() >= until, "{:?}", credentials.err());
                return None;
            };
            let laptop = Arc::new(TlsLink::new(credentials).unwrap());
            let l = laptop.clone();
            let at = address(&server);
            let (accepted, dialled) =
                meet(&server, &["laptop"], move || l.open("server", &at, "j"));
            match (accepted, dialled) {
                (Ok(on_server), Ok(on_laptop)) => Some((until, laptop, on_server, on_laptop)),
                (accepted, _) => {
                    assert!(now() >= until, "{:?}", accepted.err());
                    None
                }
            }
        });

    // Once it has ended, the open channel carries on: a certificate is checked when a channel
    // opens.
    while now() <= until + 1 {
        thread::sleep(Duration::from_millis(100));
    }
    on_laptop.send(b"[1]", b"").unwrap();
    assert_eq!(on_server.recv().unwrap().header, b"[1]");
    on_server.send(b"[2]", b"").unwrap();
    assert_eq!(on_laptop.recv().unwrap().header, b"[2]");

    // A new channel on it is refused, as not the pool's now.
    let at = address(&server);
    let (accepted, dialled) = meet(&server, &["laptop"], move || {
        laptop.open("server", &at, "k")
    });
    assert!(
        matches!(&accepted, Err(LinkError::Refused(Refused::NotThePool(why))) if why.contains("Expired")),
        "{:?}",
        accepted.err()
    );
    assert!(dialled.is_err());
}
