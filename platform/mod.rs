// SPDX-License-Identifier: GPL-2.0-only
//! Platform layer: init system (systemd / OpenRC), root escalation and the
//! host package manager, so setup and the service actuator work on Arch and
//! Alpine alike.

use anyhow::Result;

pub mod init;
pub mod openrc;
pub mod pkg;
pub mod systemd;

pub use openrc::OpenrcActuator;
#[allow(unused_imports)]
pub use pkg::{detect_pm, install_cmd, install_packages, toolchain_packages};
pub use systemd::{user_unit_dir, SystemdActuator};

/// How a platform (systemd or OpenRC) reconfigures and bounces the llama service.
pub trait Actuator {
    fn stage(&mut self, unit: &str, dropin_content: &str, fmt: DropinFormat) -> Result<()>;
    fn rollback(&mut self, unit: &str) -> Result<()>;
    fn commit(&mut self) -> Result<()>;
    fn restart(&mut self, unit: &str) -> Result<()>;
    fn reload_restart(&mut self, unit: &str) -> Result<()> {
        self.restart(unit)
    }
}

/// Service config format: a systemd drop-in or an OpenRC /etc/conf.d file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DropinFormat {
    Systemd,
    OpenRC,
}

impl DropinFormat {
    /// The format for this host's init system.
    pub fn detect() -> Self {
        if init::is_systemd() {
            DropinFormat::Systemd
        } else {
            DropinFormat::OpenRC
        }
    }
}
