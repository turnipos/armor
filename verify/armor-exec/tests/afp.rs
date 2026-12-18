//! Check capability selection without executing feature-specific code.
#[path = "../src/afp.rs"]
mod afp;

use armor_core::Features;
use armor_runtime::diskcache::CacheKey;
use armor_runtime::{Config, HostFeatures};

#[test]
fn lowering_and_disk_keys_agree_on_effective_afp() {
    let key = |features, host| {
        let mut cfg = Config::default();
        cfg.opts.features = features;
        CacheKey::for_module(cfg.build_tag, &cfg, host, Default::default())
    };
    let requested = Features::MODERN;
    let off = HostFeatures::default();
    let on = HostFeatures { afp: true, ..off };
    let no_afp = Features {
        afp: false,
        ..requested
    };
    assert_ne!(key(requested, on), key(requested, off));
    assert_eq!(key(no_afp, on), key(requested, off));

    for (host, request, expected) in [
        (off, requested, no_afp),
        (on, requested, requested),
        (off, no_afp, no_afp),
        (on, no_afp, no_afp),
    ] {
        let actual = afp::for_host(request, host);
        assert_eq!(actual, expected);
        assert_eq!(key(actual, host), key(request, host));
        // On a non-AFP Mac, disabling FlagM2 is the cache test's real contrast.
        assert_ne!(key(actual, host), key(Features::BASELINE, host));
    }
}

#[test]
fn rpres_also_requires_effective_afp() {
    let req = Features {
        rpres: true,
        ..Features::MODERN
    };
    for afp in [false, true] {
        for rpres in [false, true] {
            let host = HostFeatures {
                afp,
                rpres,
                ..Default::default()
            };
            assert_eq!(afp::for_host(req, host).rpres, afp && rpres);
            assert!(!afp::for_host(Features::MODERN, host).rpres);
            assert!(!afp::for_host(Features { afp: false, ..req }, host).rpres);
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn executor_limits_the_edited_config_before_lowering() {
    use armor_exec::{Armor, Options, host::MacHost};
    use armor_runtime::Host;

    let host = MacHost::new().features();
    for requested in [Features::BASELINE, Features::MODERN] {
        let f = Armor::with_config(Options::default(), |cfg| cfg.opts.features = requested)
            .expect("macOS executor");
        assert_eq!(
            f.cache().config().opts.features,
            afp::for_host(requested, host)
        );
    }
}
