//! What is placed on a member, as the coordinator last said it (`mag_by::Control::Placed`), and
//! which member may open which job's channel to it.
//!
//! The coordinator works out, for each member, every job with a part on that member's devices and
//! the other members that hold that job's parts ([`Placed::of`]), and says it whenever it
//! changes. A member takes a channel for a job only from a member the coordinator announced as
//! holding a part of that job, on the certificate it joined on ([`Placed::may_open`]): a channel
//! for a job not placed here, from a member that holds none of its parts, or on another
//! certificate of that member, is refused, whatever the dialling end says.
//!
//! No part runs yet, so a channel taken is closed at once ([`answer`]): the dialling end finds it
//! closed, where it finds a refused one cut short.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mag_by::{Announced, Arrangement, CONTROL, Description, Place};

use crate::member::say;
use crate::{ChannelEnd, Identity, Link, LinkError, Sender, TlsChannel, TlsLink};

/// What is placed on one member: every job with a part on its devices, where each part of it is,
/// and the other members that hold those jobs' parts, as far as the coordinator can announce
/// them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placed {
    pub jobs: Vec<Arrangement>,
    pub peers: Vec<Announced>,
}

impl Placed {
    /// What is placed on `member` in `pool`. `announce` gives the members the coordinator can
    /// announce, where each answers and the serial it joined on; a member that holds a part but
    /// is not attached now (gone, within its grace) is left out of `peers` until it joins again.
    pub fn of(
        member: &str,
        pool: &Description,
        announce: impl Fn(&str) -> Option<Announced>,
    ) -> Placed {
        let jobs: Vec<Arrangement> = pool
            .jobs
            .iter()
            .map(|held| &held.arrangement)
            .filter(|a| holders(a).any(|m| m == member))
            .cloned()
            .collect();
        let mut others: Vec<&str> = jobs
            .iter()
            .flat_map(holders)
            .filter(|m| *m != member)
            .collect();
        others.sort_unstable();
        others.dedup();
        let peers = others.into_iter().filter_map(announce).collect();
        Placed { jobs, peers }
    }

    /// Whether `peer` may open a channel for `job` to this member: the job is placed here, the
    /// peer holds a part of it, and it is the certificate the peer joined on.
    pub fn may_open(&self, peer: &Identity, job: &str) -> Result<(), NotTaken> {
        if job == CONTROL {
            return Err(NotTaken::Control);
        }
        let Some(arrangement) = self.jobs.iter().find(|a| a.job == job) else {
            return Err(NotTaken::NotPlaced);
        };
        if !holders(arrangement).any(|m| m == peer.member) {
            return Err(NotTaken::HoldsNoPart);
        }
        let Some(announced) = self.peers.iter().find(|p| p.member == peer.member) else {
            return Err(NotTaken::NotAnnounced);
        };
        if announced.serial != peer.serial_hex() {
            return Err(NotTaken::OtherCertificate {
                announced: announced.serial.clone(),
            });
        }
        Ok(())
    }
}

/// The members that hold a part of a job, a member once for each part or copy it holds.
fn holders(arrangement: &Arrangement) -> impl Iterator<Item = &str> {
    arrangement.places.iter().flat_map(|place| {
        let devices = match place {
            Place::Waiting => &[][..],
            Place::On(device) => std::slice::from_ref(device),
            Place::Copies(devices) => devices.as_slice(),
        };
        devices.iter().map(|d| d.member.as_str())
    })
}

/// Why a channel another member opened is not taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotTaken {
    /// A control channel, to a member that does not coordinate.
    Control,
    /// The job has no part on this member.
    NotPlaced,
    /// The member that opened it holds no part of the job.
    HoldsNoPart,
    /// The coordinator has not announced the member that opened it, which is not attached now.
    NotAnnounced,
    /// It was opened on a certificate other than the one its member joined on.
    OtherCertificate { announced: String },
}

impl fmt::Display for NotTaken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NotTaken::Control => {
                f.write_str("a control channel, and this member does not coordinate")
            }
            NotTaken::NotPlaced => f.write_str("the job has no part here"),
            NotTaken::HoldsNoPart => f.write_str("it holds no part of the job"),
            NotTaken::NotAnnounced => {
                f.write_str("the coordinator has not announced it as holding a part of the job")
            }
            NotTaken::OtherCertificate { announced } => write!(
                f,
                "its certificate is not the one it joined on, {announced}"
            ),
        }
    }
}

/// Takes or refuses a channel for a job that another member opened, as `placed` says. One taken
/// is closed, since no part runs yet; one refused is dropped unclosed.
pub(crate) fn answer(name: &str, placed: &Mutex<Placed>, channel: TlsChannel) {
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    let may = placed
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .may_open(&peer, &job);
    match may {
        Ok(()) => {
            let closed = channel.close();
            say(
                name,
                format_args!(
                    "takes the channel for the job `{job}` from `{}`, certificate {}, and closes \
                     it: no part runs here yet{}",
                    peer.member,
                    peer.serial_hex(),
                    match closed {
                        Ok(()) => String::new(),
                        Err(e) => format!(" (closing it: {e})"),
                    }
                ),
            );
        }
        Err(why) => say(
            name,
            format_args!(
                "refuses a channel from `{}`, certificate {}, for {}: {why}",
                peer.member,
                peer.serial_hex(),
                if job == CONTROL {
                    "no job".to_string()
                } else {
                    format!("the job `{job}`")
                }
            ),
        ),
    }
}

/// Takes the channels other members open to this one, on a thread of its own, each as
/// [`answer`] does.
pub(crate) fn serve(link: Arc<TlsLink>, name: String, placed: Arc<Mutex<Placed>>) {
    thread::spawn(move || {
        loop {
            match link.accept_any() {
                Ok(channel) => answer(&name, &placed, channel),
                Err(LinkError::Io(e)) => {
                    say(&name, format_args!("takes no channel ({e})"));
                    thread::sleep(Duration::from_millis(100));
                }
                Err(e) => say(&name, format_args!("a channel was not taken ({e})")),
            }
        }
    });
}
