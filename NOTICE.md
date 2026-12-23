# Attribution and provenance

This package is a Python translation of the **EOS-80 legacy version of
`gamma_n`** (version 3.05.10, 6 March 2018) distributed by TEOS-10
(http://www.teos-10.org), together with the library routines it calls:

- `eos80_legacy_gamma_n.m`, `eos80_legacy_gamma_n_labelling.m`,
  `eos80_legacy_gamma_n_labelling_extrapolation.m`,
  `eos80_legacy_ntp_bottle_to_cast.m`, `eos80_legacy_pot_rho_pref.m`,
  `eos80_legacy_pt.m`, `eos80_legacy_sigma.m`,
  `eos80_legacy_adiabatic_lapse_rate_from_t.m`,
  `gsw_refdata_add_ca_barrier.m`, `gsw_refdata_replace_nan.m`,
  `gsw_weighted_nanmean.m`, `gsw_gamma_discard_NaNs.m`, `gsw_resize.m`.

Original authors: **David Jackett, Trevor McDougall and Paul Barker**
(CSIRO / TEOS-10). The look-up table
`eos80_legacy_gamma_n/eos80_legacy_gamma_n_data.npz` is a NumPy conversion of
`eos80_legacy_gamma_n_data.mat` from that toolbox, unchanged in content.

Scientific references:

- Jackett, D.R., and T.J. McDougall, 1997: *A Neutral Density Variable for the
  World's Oceans*. J. Phys. Oceanogr., 27, 237–263.
  doi: 10.1175/1520-0485(1997)0272.0.CO;2
- UNESCO, 1983: *Algorithms for computation of fundamental properties of
  seawater*. UNESCO Technical Papers in Marine Science 44, 53 pp.
- Bryden, H., 1973: Deep-Sea Res., 20, 401–408 (adiabatic lapse rate).
- Bigg, P.H., 1967: Br. J. Applied Physics, 8, 521–537 (pure water density).
- Millero, F.J., et al., 1980: Deep-Sea Res. 27A, 255–264 (EOS-80).

The MATLAB toolbox as distributed did not include a separate license file, so
no license is asserted here on behalf of the original authors. If you plan to
redistribute or publish this package, check the current TEOS-10 terms of use
at http://www.teos-10.org and add a license appropriate to your own work.
