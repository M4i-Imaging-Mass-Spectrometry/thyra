# CHANGELOG

<!-- version list -->

## [4.12.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.11.0...v4.12.0) (2026-12-23)


### Features

* **bruker:** correct timsTOF 1/K0 for the tunnel pressure without a state ([#605](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/605)) ([85eed8e](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/85eed8ee5b008c03439b32c8848e777ae71f328f))
* **preview:** return the representation, analyser and default bin width ([#602](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/602)) ([b9cdb4a](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b9cdb4ae939cc4b8a24906dd8dbe7701b787cbaf))


### Bug Fixes

* **waters:** say when a run records no stage positions ([#601](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/601)) ([365dfd4](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/365dfd445299f261309cbe7197f977fd74575ad2))

## [4.11.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.10.0...v4.11.0) (2026-12-09)


### Features

* **imzml:** read zlib-compressed binary arrays ([#599](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/599)) ([c892082](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c89208232628a950a04b24a5a076ff601e840ef6))

## [4.10.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.9.0...v4.10.0) (2026-12-02)


### Features

* **waters:** place a scripted-stage run from the line file its script leaves ([#595](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/595)) ([6e3eecf](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6e3eecf22c0112f6a7f0b8933c5d1fdf5dfe11bb)), closes [#585](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/585)

## [4.9.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.8.1...v4.9.0) (2026-12-01)


### Features

* **convert:** several inputs of one experiment go into one store ([#582](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/582)) ([c984b2b](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c984b2b47f1a91de064fe059cb89da146910e92d))
* **convert:** the pixel size override takes an x and y pair ([#578](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/578)) ([e02bafd](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e02bafddd7676fdb893e79b6521ef4d542df3363))


### Bug Fixes

* **mobility:** filter non-finite values in MobilityAxis.to_uns() range ([#579](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/579)) ([46f1615](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/46f1615bdea13761c3166e436dd5efd248c2e32b))

## [4.8.1](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.8.0...v4.8.1) (2026-11-26)


### Bug Fixes

* **quicklook:** draw pixels at their measured width and height ([#576](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/576)) ([eefd3c2](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/eefd3c2ea648dda5660d67e1b4879989643f1262)), closes [#573](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/573)

## [4.8.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.7.1...v4.8.0) (2026-11-16)


### Features

* **cli:** ion-image and report subcommands draw a converted store ([#563](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/563)) ([21518d6](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/21518d62dbdd5f7bd32c588e8ce44c02b3113666))
* **converters:** store per-spectrum statistics with every summed table (schema 0.15.0) ([#572](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/572)) ([f5e3fd7](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f5e3fd7c568089ff05fe01035242271350ab907f))


### Bug Fixes

* **optical:** a short strip and a stale predictor read the same on every tifffile ([#569](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/569)) ([3fa6d69](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3fa6d6983a13116be7a5ec07f6ac59134d2d3c1f))
* **optical:** keep every plane of a TIFF that puts them behind one page header ([#567](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/567)) ([184c84c](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/184c84c1fbbbfe8be48e33da843d7650bb0c0d5c))

## [4.7.1](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.7.0...v4.7.1) (2026-11-16)


### Bug Fixes

* **optical:** leave out a TIFF cut short on every tifffile ([#565](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/565)) ([d443617](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d4436174adf0f7379adedbf75756e704fcc3b787))

## [4.7.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.6.3...v4.7.0) (2026-11-12)


### Features

* **api:** convert_msi can raise the reason a conversion failed with ([#561](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/561)) ([49c3060](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/49c3060c298056b10d0b284f8fe571e88fa8a54d))

## [4.6.3](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.6.2...v4.6.3) (2026-11-10)


### Bug Fixes

* **cli:** keep INPUT and OUTPUT out of the help's option sections ([#557](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/557)) ([cbf89e1](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/cbf89e13af77dbb9b63b1ce7ebfc004c1e742c78))

## [4.6.2](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.6.1...v4.6.2) (2026-11-03)


### Build System

* **deps:** clear the security alerts and cite the Nature Methods paper ([#554](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/554)) ([1a228ae](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1a228ae219a85685373c4673a02b25a61d592955))

## [4.6.1](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.6.0...v4.6.1) (2026-10-30)


### Bug Fixes

* **readers:** positions, pixel sizes and vendor header values are range-checked before use ([#551](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/551)) ([a0dd9bf](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a0dd9bf968dc0d3d3a4e599d774536d8f56a8a7c))

## [4.6.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.5.1...v4.6.0) (2026-10-23)


### Features

* **waters:** keep the regions a Waters method declares, on one grid as on timsTOF ([#549](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/549)) ([2d478ae](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2d478ae45889e1c10bd5d5b4e3bf558804bb958e))
* **waters:** lock-mass correction that never writes to the run, and pixels acquired twice ([#548](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/548)) ([a6f1911](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a6f19118578bc231750189c76679e49653f443c2))
* **waters:** read Cyclic IMS runs on their own drift axis, and a declared full scan as MS1 ([#537](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/537)) ([4ed59af](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4ed59af82f41fd7bf00980a682067a3267d441fb))


### Bug Fixes

* **alignment:** .mis Areas keep their region, the crop follows the regions converted, and one affine places every region ([#541](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/541)) ([0eec83d](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0eec83d7992135426e39355af3219305ea188742))
* **cli:** the calibration display marks the state Bruker's library applies ([#538](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/538)) ([a4b4849](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a4b4849b4e7ea98179de1424d66c9dc18b0cb577))
* **convert:** convert_msi refuses keywords and values the CLI refuses, and records only what it computed ([#540](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/540)) ([272352c](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/272352c7691bcd8682f03df6fcab29909ab6f42d))
* **convert:** refuse a folder of several runs, check every output file, and write the store under a temporary name ([#545](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/545)) ([4489ba5](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4489ba55956d3d367fc490c1db575b8051133dcc))
* **imzml:** judge z on every spectrum, check every array's bytes, refuse unreadable files in one line ([#535](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/535)) ([3371f88](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3371f88d85a3ba1610b1d80d157909000a295323)), closes [#521](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/521)
* **imzml:** leave MSn spectra out per pixel, as an mzPeak archive does ([#539](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/539)) ([2921a3b](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2921a3b6356c2b9cd6e4684642015cb8cd0c5efe))
* **memory:** refuse what will not fit before it is allocated, on memory and on disk ([#544](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/544)) ([cd509aa](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/cd509aa6aa6c9a2d3090d4f2cad9a186e177c673))
* **metadata:** the spectrum type and the instrument follow the converted spectra ([#547](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/547)) ([79338f4](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/79338f4fd2c2c973cecf1761ca81e869602dcde0))
* **mobility:** stated ranges drop instead of clipping, the shared imzML mobility axis is proven on every spectrum, and grid messages say why ([#546](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/546)) ([acadffc](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/acadffc1138c2d470ccdc39dabee8f398b2838b0)), closes [#517](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/517)
* **mzpeak:** keep every chunk's points, leave MSn out per pixel, and keep left-out spectra off the axis ([#531](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/531)) ([16151a3](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/16151a3baf4ba21f336accad4b5e3e19df194dd4)), closes [#522](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/522)
* **mzpeak:** refuse damaged archives by name, keep uns keys path-safe, and test only a finite grid ([#542](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/542)) ([d47b627](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d47b627a7103615cf13aa6eaab66a3749b619987))
* **optical:** store optical images as their files show them, under valid names, placed only where aligned ([#532](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/532)) ([be6358e](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/be6358e122a194779fb9392518eab5fe21d4c2e2))
* **resampling:** tic_preserving keeps the current measured inside the window ([#533](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/533)) ([e77002a](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e77002a10da1dcbe6f0a01fe4ea1a7a35c6e2ae7)), closes [#516](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/516)
* **timstof:** each frame takes its own 1/K0, the store names only the calibration applied, and MS/MS labels keep the exact precursor m/z ([#534](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/534)) ([6b0d24d](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6b0d24d382bd90d58859f428ee54d569221ecef4)), closes [#518](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/518)
* **tools:** refuse bad input in check-ontology and example-data, and never report identity for differing stores ([#543](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/543)) ([38f7dab](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/38f7dab54beeb5a9dbab0f3e6bdccba7220acbf8)), closes [#529](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/529)

## [4.5.1](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.5.0...v4.5.1) (2026-10-18)


### Bug Fixes

* **alignment:** place partly acquired FlexImaging runs by their planned grid ([#509](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/509)) ([799a806](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/799a806434a77f3517dbedf8189a51adeb4d12ef))
* **convert:** keep a complete store when Ctrl-C lands in the cleanup after the save ([#504](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/504)) ([bd81e29](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bd81e294e5b5059df9a3aa96be59c60df3069bdf))
* **metadata:** a NaN or infinity from vendor metadata is left out of msi_metadata ([#515](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/515)) ([4df7518](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4df751802efc3d0c4ef5b01d75ad62f6a1f824ca)), closes [#503](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/503)
* **metadata:** refuse malformed metadata input in one line and describe Waters spot runs ([#502](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/502)) ([e44e729](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e44e72999c993626b19e9cedeb94d22a08ca5749))
* **mobility:** the heatmap is a mean over the summed table's rows ([#511](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/511)) ([15109b6](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/15109b6a224b5174678075951e655d1e50750b7a))
* **msms:** screen the vendor's isolation windows, and rank isomer labels ([#513](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/513)) ([6cb13cc](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6cb13ccdd90d3b5992941c0d4461a006c0851ebd))
* **mzpeak:** an infinite m/z or a bad count no longer joins a TDF bin ([#514](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/514)) ([fb5ccb3](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fb5ccb3667abbbd212371a8260a44e0c9dc3b843))
* **mzpeak:** read a scan parameter of a non-integer type as not stated ([#501](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/501)) ([786aea6](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/786aea66b96d86724e66d9cadc7d92f9debccf6e))
* **mzpeak:** read an ms_level or count column with no value and the null type ([#508](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/508)) ([7f05d8b](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7f05d8b3ccabfbbf3d4b44ff757acb3cd69f5c02)), closes [#506](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/506)
* **readers:** non-finite values no longer decide the threshold or the mass range, and a mislabelled positive scan term is read on spectra ([#505](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/505)) ([2f9f178](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2f9f17892098fb8ce5f066a9194e9d4f31d55bd7))
* **regions:** a region store describes only the region it holds ([#507](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/507)) ([5ee7b44](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5ee7b4421f666849a50a9be764111e49c787f7a1)), closes [#496](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/496)
* **resampling:** the stored resampling step records the axis it describes, and two messages name the way forward ([#510](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/510)) ([e54a2c5](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e54a2c593a8a804574b334db1a3e64c748ad4c18))

## [4.5.0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/compare/v4.4.0...v4.5.0) (2026-10-15)


### Features

* **converters:** carry the raster origin as an "acquisition" coordinate system (schema 0.14.0) ([#476](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/476)) ([1e98caf](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1e98caf4ce9b0a91b269d1a4c2dd9d1ade402d01))
* **imzml:** keep ion mobility from processed imzML ([#471](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/471)) ([d84a250](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d84a250e2a359a98ffbbbd77874aedd6f2a51c11))
* **metadata:** name the sample and the spectrum representation in msi_metadata (schema 0.12.0) ([#469](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/469)) ([46064e4](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/46064e4b1717bfdde941d6a4f37810919a98bdb7))
* **metadata:** store a fingerprint of the mass axis (schema 0.11.0) ([#461](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/461)) ([92e8f75](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/92e8f758affcc842fd5e5eadc0817e8e47985306)), closes [#444](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/444)
* **mobility:** store each feature's collision cross section (schema 0.13.0) ([#472](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/472)) ([59fb0eb](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/59fb0eb656d69967a1fe100f207f70d3d3071579))
* **preview:** report the TOF width law the instrument declares ([#457](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/457)) ([eb49f9f](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/eb49f9f247770c64615345efd644eae638b44d96)), closes [#456](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/456)
* **regions:** list regions and refuse the region option where it cannot apply ([#466](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/466)) ([8cf30ac](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8cf30ac522835d0363e5cb698826c996150bde33)), closes [#448](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/448)
* **resampling:** plan one mass axis for several sources ([#462](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/462)) ([08f0ea4](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/08f0ea4be10f704836539ac08a2149606a231b8b)), closes [#449](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/449)
* **waters:** read Synapt drift time as an ion mobility axis ([#481](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/481)) ([16ab22d](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/16ab22d8f1a264139493da785987688125ea7746))


### Bug Fixes

* **converters:** average the mobility heatmap over pixels, not spectra ([#455](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/455)) ([54e4a05](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/54e4a052bc4498a10f9b341dab0047a2514787c1))
* **converters:** give each plane's table the mobility heatmap of its own plane ([#460](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/460)) ([82fea7c](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/82fea7c179111377dc7d773af467a8701d5a1501))
* **converters:** sum a repeated position in the sibling tables on every route ([#459](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/459)) ([4bdf429](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4bdf4298df62ff8a51804f298ab4bf68d8ba929f))
* **metadata:** read JSON inputs saved as UTF-16 or with a byte-order mark ([#454](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/454)) ([c911018](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c911018411367a9f796917769d203fe22306ea1e)), closes [#453](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/453)
* **mobility:** keep the summed table's edge samples in the heatmap, grid and MS/MS tables ([#480](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/480)) ([d38279a](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d38279ad36a6d424f44d237c304a26c595e8d071))
* **readers:** read mzPeak position z from a scan's parameters list ([#452](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/452)) ([bdcd102](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bdcd1026c886e1f7fb407f553e873e3d08eb1a0e)), closes [#451](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/451)
* **readers:** read the isolation windows of type-9 (DIA) frames ([#443](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/443)) ([85792a0](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/85792a070e4a51444adc1dcf75b063682358929d))
* **resampling:** keep a planned imzML's edge samples and check plan files ([#477](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/477)) ([a76a7ab](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a76a7ab7f8751b5cb834806d3f15040363cc9ab8)), closes [#473](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/473)
* **resampling:** rebin tic_preserving spectra whose bins skip source samples ([#470](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/470)) ([0fed251](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0fed251c89471e1842e5eba0260fd7a9c19803f1)), closes [#442](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/442)
* **resampling:** refuse a bin count with a width, and half a TOF law ([#458](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/458)) ([ba9324e](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ba9324e83038264508f349947eef1c9ede0a7e1a)), closes [#445](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues/445)

## v4.4.0 (2026-10-12)

### Bug Fixes

- **converters**: Centre each micrometre TIC cell on its pixel
  ([#432](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/432),
  [`55fd5ff`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/55fd5ff9b70191e374f2cc09d35099852f9ec498))

- **metadata**: Record the polarity every statement in the source agrees on
  ([#437](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/437),
  [`be2b797`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/be2b797a0021c66926f08737f538090017325c5b))

- **readers**: Test the intensity threshold on the scan-summed peak in every table
  ([#436](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/436),
  [`5aff4ed`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5aff4edfd09b8d0f5b41db5440a458cf202cd14d))

- **readers**: Yield float64 arrays from the imzML reader
  ([#438](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/438),
  [`352c734`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/352c734003a809062cc7596a21c5c7e60fbfa298))

### Documentation

- Cite the JASMS paper ([#433](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/433),
  [`26eb592`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/26eb5922455255824e1f37ffd2100cd179377293))

### Features

- **readers**: Read mzpeak-convert 0.17 archives of Bruker runs as their .d
  ([#435](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/435),
  [`565cb7c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/565cb7c7c38be9fc83679519bfbc1d56ecad3dbd))


## v4.3.4 (2026-10-05)

### Bug Fixes

- **alignment**: Place FlexImaging spots on their raster lattice
  ([#430](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/430),
  [`f0a0144`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f0a01443136e789cb62fcd21ada93584b614f52d))


## v4.3.3 (2026-10-01)

### Bug Fixes

- **readers**: Read mzPeak images by media type; record z only as stated
  ([#426](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/426),
  [`aa5ab70`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/aa5ab709729f1ac772e2aaff5dad3cb4ae9cfada))


## v4.3.2 (2026-10-01)

### Bug Fixes

- **readers**: Convert an mzPeak archive to the store of its source
  ([#424](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/424),
  [`e652f90`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e652f90482ff94844b1a1bb50ec6ae4f646e055c))


## v4.3.1 (2026-09-30)

### Bug Fixes

- **readers**: Leave out an mzPeak scan that has no position
  ([#423](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/423),
  [`f9f49a9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f9f49a938cdf64af279d752241ae36c2f784947c))


## v4.3.0 (2026-09-30)

### Bug Fixes

- **bruker**: Name the calibration state a conversion applied
  ([#414](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/414),
  [`c367dfe`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c367dfe3dff07b4ad3306ec6fd3c8999ffd14526))

- **metadata**: Do not read the area of a pixel as its size (mzPeak, imzML)
  ([#418](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/418),
  [`5818c56`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5818c56373c2afef231e797ce3c9a0512fb1ece5))

- **readers**: Read centroid mzPeak archives from the peaks member
  ([#417](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/417),
  [`9a3ece3`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9a3ece34dfcb2f659bf14d7a25d5dda045042ac5))

### Features

- **converters**: Write each row's acquisition order into obs (schema 0.10.0)
  ([#415](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/415),
  [`4ade6cb`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4ade6cb3c98b38a0d8351d63d056cf1b5b50d7df))

- **readers**: Read the chunked layout of mzPeak archives
  ([#420](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/420),
  [`b02ebbb`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b02ebbb058136782ae6c5b35fc265c417d1f66f0))

### Testing

- **imzml**: Add five pixel size test files, one per form public files use
  ([#419](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/419),
  [`ca6508c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ca6508c7c19bb5cd219ea0dcc288a65125610b8e))

- **readers**: Hold the conformance net to the registry's module table
  ([#416](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/416),
  [`c06be13`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c06be13b203189dee42e103ef4f0b4106b6fbcfe))


## v4.2.0 (2026-09-28)

### Features

- Support Python 3.14 ([#413](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/413),
  [`85e637b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/85e637b2fe1bc34ecab3c8cd8030f041dd4c090d))


## v4.1.0 (2026-09-28)

### Bug Fixes

- **bruker**: Let the database's own error win over the no-raster check
  ([`ff715c0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ff715c0d8333f1a7b29fb4c1dc4a75cf1032b787))

- **bruker**: Reach the metadata of a .d that placed no frames on a raster
  ([`e1973ff`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e1973ff1e9fc36babdf8609b39ff26e2b18e8a86))

- **cli**: Make three messages say what the code does
  ([`a0e0069`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a0e006990c4cfbc4d82dd73decc044b47dbdd8c9))

- **converters**: Read the output path when the optical pixels stream
  ([#380](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/380),
  [`2cf0d1a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2cf0d1a681f79d9bda815052015100a1d04d3452))

- **metadata**: Keep people and acquisition-PC folders out of a store
  ([#399](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/399),
  [`7b997c9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7b997c985dde048949d9cd96b43a76e03ce0b4b2))

- **metadata**: Know the electrospray family and fill the resolving power
  ([#389](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/389),
  [`24323db`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/24323db8d9454888d73e2e6682e718d0faa3afa9))

- **metadata**: Name the source in a document, locate it in a store
  ([`4cf50e6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4cf50e61b874e0d593a303e9ca757c4f44d1d3ce))

- **msms**: Merges_precursors counts precursors, not isolation windows
  ([#392](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/392),
  [`dea96b1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/dea96b1687eba6c7efb5061a9fe294b7ba0c9bb9))

### Documentation

- Add plain guides for formats, settings, the result and metadata
  ([#404](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/404),
  [`9eb9a86`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9eb9a863f6fddcee27f84cc53a089264b92454fc))

- Correct the CLI, metadata and notebook pages against the code
  ([`7d32862`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7d328622b724452f012daf702907679b16e2017d))

- Correct what the format and output pages say the code does
  ([#407](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/407),
  [`aac49f1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/aac49f1c2a5b9a3f38dc7dd8c82100b7215578a8))

- Name the metadata command where the other two are listed
  ([`873eba0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/873eba03786be5d5b43af4aaf679fb6759cfb65b))

- Point the technical pages to the guides and drop their history
  ([#409](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/409),
  [`643a085`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/643a0856930f96bd342eca5fb9a0c9a1a2a6d6d9))

- Put a plain beginner path in front of the technical reference
  ([#402](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/402),
  [`d9d1321`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d9d13218efd9d9c6dc483c16d16612213501f7d4))

- Show a real ion image on the front page and in the README
  ([#410](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/410),
  [`b613d10`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b613d100365d01a85b4f4650b7d8d5d3cab57e2a))

- Stop recommending tic_preserving where it distorts intensities
  ([#406](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/406),
  [`e550a7f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e550a7ff6a78bb2145c4b8b0a462ce3d47530f86))

- **converters**: Record the converter decomposition as design decision D24
  ([#391](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/391),
  [`71310fe`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/71310fea438cb01d3c6159205bbf4b470ed1f346))

- **design**: Propose a metadata core and an imaging profile (D23)
  ([`17b2293`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/17b22938f4a53d5c4579fd56d35582aca6b40f95))

### Features

- **metadata**: Publish the schema at a versioned address
  ([#387](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/387),
  [`f461205`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f46120588c0bb6a3b52277726964653e7e288d77))

- **metadata**: State how the source's m/z values were calibrated (0.8.0)
  ([#400](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/400),
  [`43f443e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/43f443ea0cc88764524124b1d2cc1e39bf256ab9))

- **metadata**: State which optical image the raster is registered onto (0.9.0)
  ([#405](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/405),
  [`85ad3d3`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/85ad3d3f678fc9127909500a2be1fa71836b83d4))

- **metadata**: State who built the instrument and which machine it was (0.7.0)
  ([`aba4e4a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/aba4e4ad61fad8d571271811eb6749d1cb22af06))

- **metadata**: Write a raw source's metadata document without converting it
  ([`0767cd2`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0767cd2a93d28b14595ecfaa9c9803f125a51ff6))

### Performance Improvements

- **registry**: Import a format's module when the format is looked up
  ([`5033e70`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5033e70298074aa34e0d1abcbe72db5741eb9474))

### Refactoring

- **converters**: Lift the sibling tables into a SiblingTables collaborator
  ([#378](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/378),
  [`88d926a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/88d926a15266bc65377ed933df9f476c01fc99f3))

- **converters**: One output-path accessor for both collaborators
  ([#380](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/380),
  [`2cf0d1a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2cf0d1a681f79d9bda815052015100a1d04d3452))

- **converters**: The store assemblers live with the converter
  ([#393](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/393),
  [`b610fba`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b610fbaa9f349541a753d8dfe0c799aa621f20c3))

- **metadata**: Move the CV constants out of the resampling package
  ([`7938999`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/79389995aad0876ab88dd7510883f5357eabdf57))

### Testing

- **docs**: Hold the beginner pages to the plain-language rules
  ([#412](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/412),
  [`bc2636e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bc2636eb45c5ac03d5b8de8b357594556c7c8160))

- **metadata**: Capture builder logs with the thyra_logs fixture, split the instrument resolution
  ([#389](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/389),
  [`24323db`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/24323db8d9454888d73e2e6682e718d0faa3afa9))

- **metadata**: Hold every published schema version to its recorded bytes
  ([#397](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/397),
  [`54305a6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/54305a69c82cdbfda925ad184423d074ef911dc7))


## v4.0.0 (2026-09-21)

### Bug Fixes

- **bruker**: Find optical images that are not TIFF
  ([`e7d4987`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e7d49873cfb2a008f2beba66b54623b11bb63dec))

- **converters**: Close the two gaps in the Windows rename retry
  ([`a33dc51`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a33dc5105607ded7b256168f418742819f37b638))

- **converters**: Reference_element names an element, not the .mis filename
  ([`e864bed`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e864bedb35512ab156e7ab3444ee9ba6b608c172))

- **converters**: Stop the converter burying its own defects in warnings
  ([`6e84fda`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6e84fda907fc4e1a032593e6621e9b510f796d52))

- **converters**: Take a declined sibling's name back out of the store
  ([`682d355`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/682d355ec34ad28bc537a8d076b56fb1defc9430))

- **converters**: Tolerate a reader without the new optional method
  ([`67877be`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/67877bed755d911c299e31a9a61a9b8216a55075))

- **fixtures**: Put the committed acquisition back when the swap fails
  ([`ed366e6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ed366e6a4283d23dad7d690b0b980ca46a4664bc))

- **imzml**: Refuse a document that declares no spectra, by name
  ([`fc3df74`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fc3df74762feb05f7b6f07dc26eb1ac33c31db05))

- **lint**: Pin mypy's platform so the gate does not depend on the runner
  ([`e3d6dc5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e3d6dc5ae0b77966765210441421436f6714f80b))

- **metadata**: Refuse an unconvertible pixel-size unit as a refusal
  ([`e1ac371`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e1ac371ef7e459cbbc3e663f15cac4fae8318d08))

- **notebooks**: Choose the TIC by name, run off Colab, and stop on failure
  ([`5bd3014`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5bd30149ae55c7d6fe60bf8c2cd5b251c8115b76))

- **packaging**: Ship the PEP 561 marker the classifier already promised
  ([`2113662`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/211366218378d174aaf13260ece9a5393de4f77b))

- **preview**: Say which shortfall sent an imzML back to the full parse
  ([`abf1771`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/abf17715b8e06add8ac0f51070552b2443ab148e))

- **registry**: Say what the lock covers, and delete what it did not
  ([`e0cb9b7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e0cb9b74da5b39fa658f1f8c6780256741fa1f50))

- **resampling**: PHI bins follow measured peak width, not the digitiser grid
  ([`864eff1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/864eff1a77959f7cb78c1c638ced443e8fe2d6cf))

- **tools**: Keep the caller's path out of the generated imzML, and say what the seed fixes
  ([`3127389`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/31273893af3c430700cfcd28e6347ec8522c5ca1))

- **utils**: Defer to Zarr's own rename retry once it has one
  ([`b09552c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b09552c1df2fd712879eee3edac90896c264df0d))

### Build System

- **test**: Declare PyYAML, which two tests import and only dask supplies
  ([`38655c5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/38655c59e78a2cadcc47bc505abb31964d1c3f0b))

### Documentation

- A migration guide for 4.0.0
  ([`e4c31c2`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e4c31c269d6e35ce4ad9143d58f76fefca34534a))

- Correct the bins-per-peak statistics; 70% under three, not 39%
  ([`afec2a1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/afec2a14cd5aace07457741efa367ba2864152a5))

- D21, the closed-form bin index, with the measurements behind it
  ([`4141785`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4141785a5395fd97bffc34fe5580dc859ff76c15))

- The open-time comparison was cold against warm; 1.8x, not 4x
  ([`c37f9aa`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c37f9aab4f150044e30f5a9cfa0866ec7a701b17))

- Tidy wording in three handouts and a workflow comment
  ([`f68d59c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f68d59c62bb0c97fdf99fa54bd17d179405fac64))

- Write every docstring section in the convention the repo declares
  ([`7def2f8`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7def2f8fb52bfed1ff706b3afb91f91b20a7071f))

- **ci**: Correct six claims this branch itself made false
  ([`6b63bb3`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6b63bb38eab01491c8b7a5eae9884a9d1895ae0b))

- **core**: Give the seven spine modules a module docstring
  ([`c56790c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c56790c08b813a8a57daec462039c3c4f84c25b0))

- **decisions**: D9 has shipped; mark it Implemented
  ([`281df1a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/281df1a15f0d0cf05def5eebfaf57b5b31b0f5ab))

- **decisions**: Record that lint gates the release, and recount D18's contexts
  ([`b7b1565`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b7b15652d6eabb0062111e8edd62809c4b275955))

- **deps**: Correct the stale click note in pyproject
  ([`695616a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/695616a0180ad4828d52099bcf983785fceab48c))

- **handouts**: Drop the tool name from the two style sections
  ([`4167b19`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4167b19297da516566db783b290b02726bc9dfc6))

- **migration**: Add the two v4 breaks the guide was missing
  ([`3748d60`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3748d60a947df1b38ab70124c85ef26f751be6d0))

- **schema**: Name the uns boundary, and stop hiding the dependency
  ([`229cc1c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/229cc1cbe63f7fc9215dfd7ae47d4b209ae09cdd))

- **utils**: Name the zarr release that carries the upstream retry
  ([#362](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/362),
  [`6b79635`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6b796357f6d4ee9dbdcc2a15d443a2d97db12178))

### Features

- **converters**: Say in the store where each optical image came from
  ([`896b4ef`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/896b4efe7679ad19e20f9ce5e94438a790f38013))

- **metadata**: Add the normalised acquisition section to msi_metadata (0.6.0)
  ([#370](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/370),
  [`2eea29c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2eea29cb54f439cf3f85253c96dc3a470ccf9a70))

- **optical**: Crop the alignment image to the section a conversion covers
  ([#373](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/373),
  [`ca9177d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ca9177dd0767635492a7582b9495eb35ee613fcc))

- **preview**: Report the acquisition regions of a multi-region input
  ([`dc68ee1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/dc68ee1e67fcc3b7edae9d5dbbe69fb5b9d90278))

### Performance Improvements

- **convert**: Compare bins pairwise instead of diffing them
  ([`9a41288`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9a41288aeac9749bc193f16227dbf8c42c01b9e4))

- **converters**: Compute the nearest-neighbour bin index instead of searching for it
  ([`f5c095d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f5c095d1dee9c315ab6c5d26db328ecd43e041c2))

- **converters**: Place the sibling tables' m/z by the closed form too
  ([`af9eed2`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/af9eed2937307f59fca4f507899eb381048ca078))

- **preview**: Answer an imzML preview from the head of the document
  ([`a3ec990`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a3ec9904c18c82ec1824c4043723e1e8aacbe1f5))

- **preview**: Stop the mass-range scan at the first spectrum of a continuous-mode imzML
  ([#372](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/372),
  [`8f16d89`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8f16d892a41a6cff82b019c9466acfc872fc75e7))

### Refactoring

- **convert**: Annotate the front door with the types it constructs
  ([`f8590ae`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f8590aea9fe5d9f90ad203c9021c04db8907b21e))

- **convert**: Convert_msi owns the reader it opened
  ([`58d1582`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/58d15822b1424edef9d4f4ec537f2b6e402336e3))

- **converters**: Lift the optical images into an OpticalImages collaborator
  ([`a09b372`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a09b37204d9cc837b3cbfcd9d43aefc807c4d32f))

- **core**: Type the conversion state, replacing Dict[str, Any]
  ([`fb0c772`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fb0c772a3bdc9a3dc8fc09246e83eaade64485cf))

- **metadata**: Delete the two dead fields on EssentialMetadata
  ([`76d8821`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76d88216475fb7d65c7411a3d1517bc57387d261))

- **metadata**: Lift the store's root attrs into a RootAttrsBuilder
  ([#376](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/376),
  [`2efcb25`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2efcb2506ac2d53d8b656c911900546c3a81fb34))

- **metadata**: Lift the table uns block into an UnsAssembler
  ([#375](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/375),
  [`e8f4da6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e8f4da668ca50a256d8b9250c16dca32af3e0348))

- **readers**: One convention for declining a capability
  ([`af13c64`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/af13c6413d93bd0f30dcdf728d174b863ca57869))

- **readers**: Remove batch_size, which selected nothing
  ([`067cac6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/067cac6bbadf724286b5c5a973b121bbd10001ef))

- **resampling**: Lift what decides the mass axis into an AxisPlanner
  ([#377](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/377),
  [`ca7618a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ca7618ae0c24f0201b5ed71f420024a7ac4ad80e))

- **resampling**: Make the resampling strategies the operator the converter runs
  ([#374](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/374),
  [`67b7f2f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/67b7f2ff56e430bbda34a7c78a70c85087e26ce6))

- **resampling**: Move the binning and interpolation operators out of the converter
  ([`1e2cc8e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1e2cc8e89e43df4f4fb1b3976d26f168b16d4dad))

- **utils**: Retire the Windows rename shim, closes #341
  ([#368](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/368),
  [`52d0a52`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/52d0a521adafd2fba22269137f5c1eae285ea936))

### Testing

- A store-identity harness for the converter decomposition
  ([#349](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/349),
  [`8c9ce17`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8c9ce17920e0f00346b3c9eba48247b4de3cf68c))

- Read the isolated stdout before click closes it
  ([`759587f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/759587f1694406313a058f7e68099e8f5c03fd78))

- **converters**: Build OpticalImages without a converter
  ([`411ec38`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/411ec384c46bc5e952f8af6363d20912138e9ae7))

- **fixtures**: Refuse before the build script deletes what it rebuilds
  ([`4447bfb`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4447bfb079f907d3a15d57f4e1c55a3595be2dcc))

- **lanes**: Decide lane membership from the directory, not a decorator
  ([`6579b01`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6579b011e0fe341b000ea238768fbe5a27201309))

- **logging**: Move two tests PR #324 added onto the thyra_logs fixture
  ([`9d5f0bf`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9d5f0bfa479203a1c49f784a6a1d215ec058681e))

- **logging**: Put the dropped-image test on thyra_logs, not caplog
  ([`a861082`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a861082e14c8fa016c814e067e3f80f86d72e509))

- **logging**: Stop one CLI test deciding what every later test can capture
  ([`f6e6a51`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f6e6a51d7ff797c6c6542e610149096c035a6fd6))

- **preview**: The empty-file fallback no longer pays for a parse
  ([`2e7b426`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2e7b42647a2cedfa4a287289febc93423d739dd7))

- **readers**: One conformance suite for all seven readers
  ([`45106b5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/45106b51fe75d983bf4c6251f76174a00a56aba5))

### Breaking Changes

- **imzml**: An imzML whose <spectrumList> holds no <spectrum> elements now raises
  `ConversionRefused` out of the reader's parser initialisation, where it raised `IndexError` out of
  pyimzml's constructor. `ConversionRefused` subclasses `ValueError`, so a caller catching
  `Exception`, `ValueError` or `ConversionRefused` gains the message and loses nothing; one catching
  `IndexError` -- which was never an outcome Thyra documented or intended -- no longer sees it.


## v3.23.3 (2026-09-14)

### Bug Fixes

- **bruker**: Answer the three retired constructor keywords
  ([`9a09cf1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9a09cf19da163139523455d00401420f63591a15))

- **bruker**: Harden the shared .mis parser against entity expansion
  ([`57e733e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/57e733ea0f5b102db31dd92e823ad8790de006ec))

- **bruker**: Refuse an entity-bearing .mis out loud, naming the file
  ([`d1144ae`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d1144aedc54521f9ac0772e09a647266b46a29b1))

- **ci**: Catch user-home paths, which the lab-share guard structurally cannot
  ([`9331c33`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9331c337682d3206b03a90cea3165ca6a98cb41c))

- **cli**: Hide --format, the flag with one legal value
  ([`d56ed49`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d56ed490c42838b8eef775c32ea884dca9c66a98))

- **deps**: Import defusedxml unconditionally, drop the stdlib fallback
  ([`e8e3896`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e8e3896e32ba5e779aadcca0546b765567f015f2))

- **deps**: Let a missing spatialdata fail at import instead of degrading
  ([`c3f0c81`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c3f0c816a0909393a51b44105f27f16a616e6047))

- **resampling**: Gate tic_preserving on the axis the conversion builds
  ([`a3e20c9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a3e20c9d960bf3152b606ad6150f25a0de97404a))

- **resampling**: Make the re-gate a module-level function, not a method
  ([`5bb9228`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5bb92287fbe71f3442b841a247873e380d6ec4f5))

- **utils**: Resolve relative store paths so a fitting store cannot lose keys
  ([`fba01ed`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fba01edecc71d1526ba4b4aa84ea86b7aa39b2a0))

### Documentation

- Correct three pages that describe a tree that no longer exists
  ([`1c7e48c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1c7e48c97cf5aad69e285bc8e757f2c54e6ff24d))

- Name ConversionRefused in the seven Raises: blocks within reach
  ([`d53de2f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d53de2fc1c1d21aee20a311a16f6833582101eb5))

- Warn that a relative path can lose an array, correct the depth figure
  ([`fc4def9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fc4def961991a99b1795e40c72afd3eeafcd8526))

- **bruker**: Say what each consumer does with the .mis refusal
  ([`d060ee0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d060ee08f3d4bb00a280dc170b023b9608d737e9))

- **converter**: Name the exception each docstring's code actually raises
  ([`0668de2`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0668de20859fa30345068bb23fca6ffcfc8cb210))

- **converter**: The two Raises: blocks this branch left saying ValueError
  ([`25d989c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/25d989c0443d5e2799872bc2450c5d816b6aef8b))

- **resampling**: AxisType.UNKNOWN is not refused where the docstring said
  ([`7f44105`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7f44105fbac399dc0425e76d6751925bdba9d5f2))

- **resampling**: Name ConversionRefused where the code refuses
  ([`94e13ce`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/94e13ce10c7f75d7ccd999a338f9341b7a46be06))

### Refactoring

- Delete the timsTOF utils package nothing has imported
  ([`bcc6ffd`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bcc6ffdf0bc47f3d92087d80b650c3f4a14dddf1))

- **bruker**: Parse a .mis in one place
  ([`6f37c91`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6f37c91aa32a95af25a45a6d14c31b44a499dbda))

- **core**: Delete the LIL-matrix pair D10 and D11 left behind
  ([`f4fe411`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4fe411d55890eea5bebb2c1c4a40d75a7867f56))

- **imzml**: Delete the dead _get_xml_parser defusedxml fallback
  ([`87be482`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/87be4828eb396020aea25a1c7098079e9896ad72))

- **resampling**: Extract the re-gate so the complexity gate stays green
  ([`75fb516`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/75fb516543f6057b51fdc8bf9adb4460034387b5))

### Testing

- Assert absoluteness the way the running platform spells it
  ([`5be3334`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5be333487d2fe815a3275b98037ffec391059db5))

- Delete two Bruker test files that execute nothing, gate the third
  ([`07ef45e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/07ef45e7c9b450b78ff4071a5c73126cf4f7d288))

- **registry**: Pin the refusal convention on a format nobody registered
  ([`18d2642`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/18d2642f80cf69fb59e1414f3f54b8a61f5827be))

- **registry**: This assertion is not the only holder, the same commit added another
  ([`e783927`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e7839270a6bf6e56b2f2cdccf710ce13b00f41df))


## v3.23.2 (2026-09-09)

### Bug Fixes

- **cli**: Drop unusable intensities, refuse earlier, name ignored flags
  ([`bcadbf0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bcadbf031bcc8a7d1baf97e2f8974e3b5926fe82))

- **convert**: Keep bound peaks, rebase a 0-based imzML, warn on overrides
  ([`5b0655c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5b0655cf92278704854f441e6bb0454972a48a91))

- **convert**: Per-table average, refuse an empty store, per-axis pitch
  ([`3b9c833`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3b9c833ccd2fa92529081a44fde21e8861c32312))

- **convert**: Sum duplicate pixels, refuse a wide axis, clean up on Ctrl-C
  ([`423da85`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/423da8515aa5759335f16f79028b365ab9c5411e))

- **deps**: Drop the vestigial lxml declaration, close the API argument gaps
  ([`77b1096`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/77b1096a7f69447624e25208777d29e2c23eb979))


## v3.23.1 (2026-09-08)

### Bug Fixes

- **waters**: Fit the raster to a lattice, and to the converted functions
  ([`1ff46ec`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1ff46ecabe2f23840623e08f4f19627f68c4fd6e))


## v3.23.0 (2026-09-08)

### Features

- **converters**: Fold the in-memory converters into the streaming route
  ([`8eb9f76`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8eb9f76bcd4a7fe35e191398db26a7550d09f662))


## v3.22.0 (2026-09-08)

### Features

- **cli**: Drop --sparse-format, CSC is the only layout written
  ([`3410a58`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3410a585c6f02d700205e03373ad47c03bdb5519))


## v3.21.1 (2026-09-08)

### Bug Fixes

- **convert**: Size --streaming auto from the source and the axis it writes
  ([`c0f54c7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c0f54c7abbffc8814818abcdc927e26c5cfb8b8b))

- **waters**: Refuse an acquisition whose stage never moved
  ([`8a79d4c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8a79d4c73fbd5aaa26f93a3a5356595f4f3e973b))

- **waters**: Take the raster pitch over the intervals, not the positions
  ([`6b87d00`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6b87d00cae2f63acad0d3a5b40ec6d52f4f1fdd5))

### Documentation

- Refer to datasets by registry name, not by lab-share path
  ([#221](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/221),
  [`175f189`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/175f18935550d41dc1cd89c019de8876fa4512af))

- **decisions**: The DESI grid premise, and what the size estimate counts
  ([`cf70c6d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/cf70c6d570fc01a4cdb7195e0bb3d77570f43797))

### Testing

- **convert**: Say why an untyped source takes the centroid branch
  ([`b02c43c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b02c43c082526dc683a7694559cc309cd454e010))


## v3.21.0 (2026-09-08)

### Features

- **converters**: Drop the streaming COO route, refuse csr on the one that remains
  ([`ca16090`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ca16090f73339a226e04bfd3b58db5906e5873af))


## v3.20.0 (2026-09-07)

### Documentation

- **decisions**: The grid at the default axis, the cold share, and the indexed mapping
  ([`67e9ba3`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/67e9ba30f32296b8ca79bb01a77a97da806975b7))

### Features

- **converters**: Map a frame's unique m/z once and gather by its inverse
  ([`7749ba1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7749ba1803561354c938a5761ad7234e7bc3ac7a))


## v3.19.2 (2026-09-07)

### Bug Fixes

- **msms**: A refusal must not call a 32-window run a single precursor
  ([`e5fedfc`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e5fedfce0225b3c83559e8461d57eac39fae28a8))

### Documentation

- **decisions**: A second acquired schedule, and the share census behind it
  ([`a6e6481`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a6e6481f364b536d62a2032d644ced70a79592f7))

### Testing

- **msms**: The split on real PASEF, and across schedules that differ
  ([`0422b38`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0422b38f770db23a62db56d9ea9802409c4e49ef))


## v3.19.1 (2026-09-07)

### Bug Fixes

- **waters**: The laser positions decide which functions hold the image
  ([#210](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/210),
  [`76142bc`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76142bc21b4b3f911862397b34bf6e3adf8fb3d0))

### Documentation

- **decisions**: D7 restated against the files, with what the chunking costs
  ([#210](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/210),
  [`76142bc`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76142bc21b4b3f911862397b34bf6e3adf8fb3d0))

- **decisions**: Record the verified whole-image profile conversion in D7
  ([#210](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/210),
  [`76142bc`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76142bc21b4b3f911862397b34bf6e3adf8fb3d0))

- **notebook**: The explore notebook reads the sibling tables
  ([`98500ba`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/98500bab5ab2f08064b8d000f534f43161ff6abe))


## v3.19.0 (2026-09-07)

### Bug Fixes

- **waters**: Convert the MS1 functions only and record the MS/MS ones
  ([`0dae3c1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0dae3c1768bd4a5365c8e01d120700bc5d191bfd))

### Documentation

- Design decisions page, and the vendor centroid described as measured
  ([`0dae3c1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0dae3c1768bd4a5365c8e01d120700bc5d191bfd))

- Index, README, CLI, formats, output-format, metadata-schema and API
  ([`26001c6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/26001c6048dd2616f3e23cf92ecc7af8d33f5fe2))

- **decisions**: The Waters MRT profile default belongs on the record side of D1
  ([`3aa3079`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3aa3079c569c95abf891d286c6a1c5936d30f84a))

### Features

- **converters**: One raw read per frame per pass serves every table
  ([`26001c6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/26001c6048dd2616f3e23cf92ecc7af8d33f5fe2))

- **defaults**: The instrument's record, the MS/MS split, and a memory guard
  ([`d33f5a0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d33f5a081bbdfb1bb29ed142feeafa3efc533096))


## v3.18.0 (2026-09-07)

### Features

- **waters**: Expose the profile trace behind the vendor centroid
  ([`192da5e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/192da5e943447195074287c10e6b0f1fe616bba0))

- **waters**: MRT runs default to the profile trace on a digitiser-matched axis
  ([`62d7510`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/62d7510246ba5e656bb215d674ccd7977b9dcefa))

### Refactoring

- **cli**: One --tof-law flag in place of --tof-a, --tof-b and --bins-per-fwhm
  ([`9e79ae8`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9e79ae83c82889b005bd954da0e20fe57df4bfab))


## v3.17.1 (2026-09-07)

### Bug Fixes

- **optical**: Keep the old tolerance and bound while streaming TIFFs
  ([`f6c0104`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f6c0104ac1663bca54a545bae952316e695b146e))

- **optical**: Stream optical TIFFs into the store instead of holding them whole
  ([`e4c0117`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e4c0117d52e374e9783788fc2f7aa708bae5120f))

### Refactoring

- **converters**: One chunked CSC column sort for both routes
  ([`3507dd3`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3507dd3cf86e238559bbf77d9f0a2ccf98fe5fd2))


## v3.17.0 (2026-09-07)

### Bug Fixes

- **streaming**: Sort CSC columns when pixels arrive out of raster order
  ([`4c0b697`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4c0b69731b2c2bf1855a7244b1d541c165edb1b3))

### Features

- **mobility**: Build the sibling tables out of core
  ([`103353b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/103353badf63f865b05835933231ff6bde6fe5d2))


## v3.16.0 (2026-09-07)

### Bug Fixes

- **mobility**: Refuse a grid table that will not fit in memory
  ([`1c92b1b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1c92b1b1ecf8c33bfdf3b9c60539b66894495f3e))

### Features

- **mobility**: Bin a TDF point cloud onto a common mobility grid
  ([`c14ccbf`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c14ccbfd04d0c883f5a5331cff32b247ef739494))


## v3.15.0 (2026-09-06)

### Bug Fixes

- **msms**: Keep isomer precursors apart, and label features intrinsically
  ([`a7d61f5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a7d61f500789146d0a4752c36a307f44c57e3b09))

### Documentation

- **msms**: Place the demultiplexed table against the prior art
  ([`9f86963`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9f869631893f5869253f20d938aff2e563f6d787))

### Features

- **msms**: Split a PASEF frame into per-precursor spectra
  ([`3afca1b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3afca1bd0a42c2947aeda467fcd91e94db2e0e8b))

- **schema**: Name the demultiplexed table in the metadata block
  ([`fce3fc8`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fce3fc8e0c477f3a5e39c3b65f4034268182adcf))


## v3.14.0 (2026-09-06)

### Features

- **msms**: Record the fragmentation of an MS/MS acquisition
  ([`dc01af9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/dc01af998c638835364cfc81bf748ceaaa81cea7))

### Refactoring

- **schema**: Group the instrument fields out of _build_ms_analysis
  ([`f831e1d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f831e1d918a2b52a2fc01616a31db2f7e4255b1f))


## v3.13.2 (2026-09-06)

### Bug Fixes

- **converters**: Store the mean, not the sum, as the 3D average spectrum
  ([`15dedf4`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/15dedf4edd7b818ff778898aa01f962c8969a104))


## v3.13.1 (2026-09-06)

### Bug Fixes

- **metadata**: Read stores through an extended-length path on Windows
  ([`ead3f68`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ead3f6854e3a96892ea026f337ae3d27dcc41f9e))


## v3.13.0 (2026-09-05)

### Features

- **mobility**: TDF mobility axis, mass-mobility heatmap and CCS
  ([`471320f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/471320f90cfda84e0ab7b291512646825f7d14e9))

### Refactoring

- **metadata**: Split the ion mobility block builder below the complexity threshold
  ([`bfeba4e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bfeba4e569729d48d8d72c565bcb8c434653d514))


## v3.12.0 (2026-09-05)

### Features

- **imzml**: Read the ion mobility array and write the mobility-resolved table
  ([`6e610ec`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6e610ecb9036c7eb305659db3849841f5f50e70e))


## v3.11.0 (2026-09-05)

### Bug Fixes

- **bruker**: Load the bundled Linux library under its shipped name
  ([`7077e71`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7077e71bdf212bc8a4d47771be1bda85881139e3))

- **bruker**: Read every TIMS scan of the right frame
  ([`76749d7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76749d7cbb112940010e37719ed5dc7c8db2dec9))

### Features

- **metadata**: Record the mobility dimension and how TDF frames were summed
  ([`89070dd`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/89070dda674c4d521b16a24a4043268a04dc0d24))


## v3.10.1 (2026-09-02)

### Bug Fixes

- **solarix**: Open peaks.sqlite on UNC paths
  ([`21f4f3b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/21f4f3b54ea6a344739959b96799e4199ed7171f))


## v3.10.0 (2026-09-02)

### Documentation

- **handouts**: Add upstream handouts for spatialdata #1178 and zarr #4304
  ([`f34a5d0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f34a5d0b0ed8525290a460fe41003434fd386ea8))

- **handouts**: Convert the remaining poetry instructions to uv
  ([`b3bbf51`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b3bbf511ab249d87b335d4667db3cbafda4edfab))

- **handouts**: Replace the stale poetry commands with uv
  ([`d4f1324`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d4f1324aa3016c42e3a039f65e6b410d2e74223d))

- **solarix**: Record the imzML cross-validation results
  ([`ee28d33`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ee28d337987eab4279aaacf8c695b28b525619f7))

### Features

- **readers**: Native solariX .d reader via peaks.sqlite
  ([`3baa953`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3baa953ce07f31ffa2701c77a5f6b3ad122e7021))


## v3.9.0 (2026-09-01)

### Documentation

- List mzPeak in the supported formats
  ([`b09769c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b09769ced215c1d8dba442e2c4744a05fd7076bd))

### Features

- Experimental mzPeak reader
  ([`4bd6062`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4bd60621615d1f4a76bb0f5111b8516c5ba156b4))

### Testing

- Cover the mzPeak reader, extractor and imzML parity
  ([`23304e7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/23304e79d7e4bd50a73f66e30a09d20d1bcc4f81))


## v3.8.0 (2026-09-01)

### Features

- **resampling**: Recognise Waters, FT-ICR and exported timsTOF
  ([`7acb525`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7acb5255b9fe98fb5f47b93a26b096aa7ad51903))


## v3.7.5 (2026-09-01)

### Bug Fixes

- Raise the zarr floor to 3.1.6 so auto-sharding cannot pick 1 KB chunks
  ([`a86a94f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a86a94f82dcf0fedbc05c9874346ca0850fa0cdf))


## v3.7.4 (2026-08-31)


## v3.7.3 (2026-08-28)

### Bug Fixes

- Store non-numeric uns lists as JSON so read-back cannot segfault numpy 2.1-2.2
  ([`ca6f2a7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ca6f2a760ac1f3ad1c25edb727f7b4a0b2c4d74b))

### Documentation

- Add validation workflow notebook with Open in Colab badge
  ([`8d06236`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8d0623678d549f302222c659dead0495c6af85e8))

- Clarify local (non-Colab) runs of the validation notebook
  ([`7e623c4`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7e623c40c43809bf931e2c8a127813d08a70b016))

- Floor numpy at 2.3 in notebook install to dodge string-array deepcopy segfault
  ([`ca900f5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ca900f51c9edd7145901f6b6ce4d139f5509288f))

- Keep Colab numpy untouched, work around numpy 2.1-2.2 StringDType deepcopy segfault in ROI cell
  ([`6f85aac`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6f85aac3c676b2129a7de7044e1d6d0927a5db98))

- Make validation notebook run end to end
  ([`349cc0d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/349cc0d543aa9e4e56b7ccfebca4d44b32f1ba86))

- Pin pandas below 3 in notebook install to keep Colab runtime alive
  ([`177ce9a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/177ce9a81025128ba4249ee1a55e2fae05cd4098))


## v3.7.2 (2026-08-26)

### Bug Fixes

- Refuse silent peak drops in _map_mass_to_indices
  ([`f062233`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f062233b0dc7ab97f684d956bdd6cd1d939e5843))


## v3.7.1 (2026-08-26)

### Performance Improvements

- Cut per-spectrum recompute across the conversion hot loops
  ([`edfd4d1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/edfd4d15ffc396e59fd3fc0469d7203f246211a6))


## v3.7.0 (2026-08-26)

### Features

- Record the resolved resampling plan in processing provenance
  ([`e7f24c0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e7f24c0839ba4f4e0abdfa06837bb186b608d757))


## v3.6.0 (2026-08-26)


## v3.5.1 (2026-08-26)

### Bug Fixes

- Convert imzML pixel size to micrometres using its declared unit
  ([`adeb252`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/adeb252ee819827538b3c98e86b6942f77eb589e))

### Build System

- Sync uv.lock with the 3.5.0 version bump
  ([`9b91660`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/9b916607dc0970ef9e40bc26004bdb7826b06e41))


## v3.5.0 (2026-08-25)

### Build System

- Move project metadata to PEP 621 [project] table
  ([`4410adf`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4410adf98e81355c221e4d578934e645ce8dad54))

- Swap the build backend from poetry-core to hatchling
  ([`b6cb013`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b6cb013a1c2cb810664dfc98079e171a0cc83576))

- Switch dependency management from Poetry to uv
  ([`dc14d0c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/dc14d0c670db782b791ef2248844daaab291c0e7))

### Documentation

- Update developer commands from poetry to uv
  ([`9694229`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/969422914891857d7cf77114d761507df7ecf3aa))

### Features

- Recognize Shimadzu imaging formats (.imdx, .kbd) with imzML guidance
  ([`21b9a56`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/21b9a562e54f99b02ce5310dcee99c3c40ad1103))


## v3.4.0 (2026-08-19)

### Features

- **resampling**: Recognise PHI ToF-SIMS instead of defaulting it to constant
  ([`ea21fa6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ea21fa6ba695d3d4ab48b0e50f5e5a59600b2a25))


## v3.3.0 (2026-08-13)

### Bug Fixes

- **converters**: Stop the annotation hook pinning the CSC memmap open
  ([`6e2267d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6e2267d5ba9c8a2db1fecd11b3ddb300a4b86167))

### Documentation

- **phi**: Say plainly which paths are untested, and invite the data
  ([`d70a93a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d70a93ab70a0db127bec7cc505b38b42851ec768))

### Features

- **readers**: Read PHI SmartSoft-TOF ToF-SIMS .raw data
  ([`bea94f9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bea94f9622fe3307b464e7815038b31ec3f2256c))


## v3.2.2 (2026-08-03)

### Bug Fixes

- **converters**: Keep a volume's pixel footprints two-dimensional
  ([`110d5e7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/110d5e78ba898af8db18620ce9fd3398704aa3bd))


## v3.2.1 (2026-08-03)

### Bug Fixes

- **converters**: Stop the PCS pre-scan sizing columns for spectra it skips
  ([`b8ef02a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b8ef02ae885c621fd6423a69058d3391cddc8264))

### Documentation

- **changelog**: Backfill the v3.0.0 entry the generator dropped
  ([`f831c28`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f831c286d36c95c6073c04d2bb640ed8bb6a50ac))


## v3.2.0 (2026-08-03)

### Documentation

- **output-format**: Retire the "pixel shapes are still 2D" limitation
  ([`c42b7b2`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c42b7b2293d2bda99889d944bd0dbd2c6733ba1d))

### Features

- **converters**: Give a volume's pixel footprints their slice depth
  ([`7317792`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7317792a79f5fe55a9306edf2934cf5348ada494))


## v3.1.1 (2026-08-03)

### Performance Improvements

- **converters**: Make PCS the streaming default and drop the size threshold
  ([`291bdfd`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/291bdfd496afe003f747372f7dfa95d7ea85b402))


## v3.1.0 (2026-08-03)

### Bug Fixes

- **deps**: Declare click, tifffile and xarray as runtime dependencies
  ([`74cb21d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/74cb21da08aa14d4d3a6e46891205f9421c9209c))

### Documentation

- **tests**: Record that the whole imzML corpus is 1-based in x and y
  ([`d92e2a9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d92e2a95ddbec90bc8995fb0fbdf7e164a8f8af2))

### Features

- **converters**: Give the 3D TIC volume a real z spacing
  ([`255c177`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/255c177c8816f3c7381ce89dc5306a6d2039398c))


## v3.0.3 (2026-08-03)

### Bug Fixes

- **cli**: Put every --help option in a category, and keep it that way
  ([`bbc7865`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bbc7865b11dc44c726454a25802fa621f8224b1f))


## v3.0.2 (2026-08-03)

### Bug Fixes

- **converters**: Guard the streaming COO path against out-of-grid coordinates
  ([`2012287`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2012287acbf56d74d72b985e20e1376116fd22d5))

### Documentation

- **handouts**: Mark H's remaining item blocked, not merely open
  ([`5ac757a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5ac757a8a3abe99a85718a0b25fb7bd7a2e7b76b))

### Testing

- **converters**: Assert a named pixel's stored spectrum on all three write paths
  ([#150](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/150),
  [`3caad06`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3caad062d3e63e73a86b5d5e8b964fb0b5212b9f))


## v3.0.1 (2026-08-03)

### Bug Fixes

- **converters**: Store the 3D TIC volume on the axes it declares
  ([`4f0cf46`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4f0cf468591230db6fddb65ce5278cb1b3718b59))

### Documentation

- Correct six false statements and document the preview entry point
  ([`7756a4b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7756a4bf2dc7066c66150d074fa7cf59808a4593))

- **handouts**: Add the loose-ends handout and refresh the index
  ([`36ea1fe`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/36ea1fe0c5fea05594ecb79b7ef9e904ac74e3c3))

- **handouts**: Record that the release-actor bypass does not exist
  ([`7ab456d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7ab456d7ea38a73b5a6b4d610e6e855cfb7ba856))

- **handouts**: Route the index to what is actually open
  ([`97a1928`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/97a1928a9ac51ae20609a43ad0fda0dc7562d245))

- **tests**: Record what the local imzML corpus can and cannot exercise
  ([`fcad673`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fcad67361928dd918c6e396a2b035f5349cc0d74))

### Testing

- Repair the integration lane's streaming-converter fixtures
  ([`6247407`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/624740741cf00ddcb703f9407189d9fe68b17835))


## v3.0.0 (2026-08-02)

<!-- Hand-written. The generator rendered this section empty; the six commits
     below are `git log --no-merges v2.3.1..v3.0.0`. -->

### Bug Fixes

- **converters**: Drop the PCS path's phantom pixel rows, and refuse depth
  ([`87f287c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/87f287c4b10b78ab3acea1a91d0bd2959a7be25b))

- **converters**: Give the PCS store the root attrs and obs column it skipped
  ([`2c719d4`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2c719d4fbbd8d12416d16bf67b0fc488a79f9441))

- **imzml**: Read file_mode and uuid from the file instead of by luck
  ([`d61a09f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d61a09fa0e6324fd26e0f2cc382e433dfe5d1e7e))

- **imzml**: Rebase z on the file instead of clamping z-1 at zero
  ([`76c18b8`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76c18b88eb9945cda58e4c749260e54f1525101e))

- **metadata**: Refuse a dataset with no mass range instead of inventing one
  ([`3cae48b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3cae48bceab94dceeadc50acb58e638447930f8f))

- **resampling**: Drop out-of-range peaks instead of folding them into edge bins
  ([`ef59115`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ef591158e0f44d9370bee3f1759e58270f65d090))

### Breaking Changes

- A PCS store's row indices change. Nothing migrates an existing one.

  The streaming-PCS path wrote one row per grid position where the other three
  write one per acquired spectrum. Acquisitions are polygon-shaped and the grid
  is their bounding box, so the corners came out as all-zero rows. On real
  `pea.imzML` that is 17,423 rows against 12,737 spectra, 4,686 of them empty,
  with a shapes polygon for each phantom. All four paths now agree at 12,737.

  This affects any store written by the streaming path with `use_csc=True`,
  which is chosen automatically for large datasets. Kept rows keep their *grid*
  index as `instance_id`, gaps and all -- only the row offsets compact. The TIC
  image stays full-grid, deliberately: it is a dense raster, not a per-pixel
  table, which is why `sum(TIC) == sum(X)` still holds.

  **Migration: reconvert.** Nothing rewrites an existing store in place, and
  code that indexes rows positionally will read the wrong pixel. Index by
  `instance_id` rather than by row offset and the change is invisible to you.

  To tell the two layouts apart on disk, count the root attrs: a store written
  before v3.0.0 by this path has 7, missing `coordinate_systems`,
  `format_specific_metadata` and `msi_dataset_info` (see the second commit
  above), and has no `obs/region_number` column. A v3.0.0 store has 10 and the
  column, on every path.

- `n_z > 1` is now refused on the streaming path rather than silently
  flattened. The PCS scatter indexes rows by `y * n_x + x` with no z term, so a
  multi-plane acquisition summed both planes onto one and returned success.
  Use the 2D or 3D converter, which the refusal message names.

- Stored values also change, without a row-layout change, for two inputs:
  resampling with a narrowed mass range (`--resample-min-mz` /
  `--resample-max-mz`) no longer piles the discarded part of every spectrum
  onto the first and last bins, and a dataset from which no spectrum yields a
  peak is now refused instead of being given an invented `(0.0, 1000.0)` mass
  range that also sized the common axis.


## v2.3.1 (2026-08-02)

### Bug Fixes

- **convert**: Let a reader's refusal out of the streaming size estimate
  ([`27ad37c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/27ad37c95e2b5e19850cb90d4d94be9118e6f46d))

- **imzml**: Remember a refused imzML instead of parsing it again
  ([`8ec81c7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8ec81c76585d021f8b0cc774813eb41af914d97a))

- **imzml**: Validate pyimzml's parser state against the .ibd
  ([`f8e7009`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f8e7009d57f0893c935619a131b29e043dc46ea3))

### Documentation

- **fixtures**: State the corpus's measured compressed size
  ([`a3cb821`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a3cb821053d42ea8ef5dd436147a71a40278194c))

- **imzml**: Describe what the .ibd validator refuses
  ([`0995a12`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0995a12e285d77c4ae0201f8a86a0fc3bcf5a865))

- **imzml**: Write down the pyimzml hazards that correctly get no code
  ([`21ab15a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/21ab15a95513c0864be6103198cfd9e85dd98879))

### Testing

- **fixtures**: Add a hand-authored imzML corpus that pyimzml did not write
  ([`540efd1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/540efd18c6065bfcd222c366cb82079affdb28bc))

- **fixtures**: Assert the structural property each hand-authored pair exists for
  ([`362c604`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/362c60480784413323eb2530c29f664eb08bd090))

- **fixtures**: Guard the .gitignore negations and correct three stale notes
  ([`15d07da`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/15d07dae798397f6d171495ff38b7a97bf2e948b))

- **imzml**: Invert the two-precision characterisation onto the refusal
  ([`a48ff88`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a48ff880297d5c51c23417eae472b405b6995cfa))

- **imzml**: Resolve the .ibd in tests the way production resolves it
  ([`00a7de9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/00a7de928184b1fd93184dcc561ae4ce666601a9))


## v2.3.0 (2026-08-01)

### Bug Fixes

- **converters**: Stop the streaming-PCS path inventing its own provenance
  ([`09a2db7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/09a2db767bc0ee52fb099499b6098572472f4adb))

### Features

- **imzml**: Take spectrum representation explicitly, as SCiLS does
  ([`5c7aa29`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5c7aa294c0d64e1cab31d7828b24a379bf01cf04))


## v2.2.4 (2026-08-01)

### Documentation

- **resampling**: Source the SCiLS claims, and stop recommending a forbidden pairing
  ([`90df8cc`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/90df8cc837ed10e0df569a501d9e7550a038ad6f))


## v2.2.3 (2026-08-01)

### Bug Fixes

- **metadata**: Read the declared spectrum representation, don't infer it
  ([`d6c080e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d6c080e2b8caf1b7cfbbb402fe6809c7e6b83c9d))


## v2.2.2 (2026-08-01)

### Bug Fixes

- **resampling**: Stop handing unknown modalities MALDI-TOF resampling
  ([`f98bc3e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f98bc3e56407b0554e3e1df0842530a7e8db1164))


## v2.2.1 (2026-08-01)

### Bug Fixes

- **imzml**: Parse with ElementTree so unindented CRLF files load
  ([`b9fe017`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b9fe01726efbcf5270bebe49af10b6dbfdeb5da6))


## v2.2.0 (2026-08-01)

### Features

- **resampling**: Give tic_preserving a gap tolerance, as Cardinal and matter have
  ([`954c95d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/954c95d7f2955adeea03a65d048010a8e25b8e94))


## v2.1.0 (2026-08-01)

### Documentation

- **handouts**: Record the SCiLS baseline for resampling
  ([`35fc7e7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/35fc7e72aecd8c57494d9eaffae208f486739982))

### Features

- **readers**: Default the raw mass axis cap to SCiLS's 10 million bins
  ([`93eb229`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/93eb229371bd07ba5d43647fc3ea236c59ae3265))


## v2.0.4 (2026-08-01)

### Bug Fixes

- **resampling**: Stop dropping negative bins, and correct the docs
  ([`96938e3`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/96938e3c60b3331106ff14e06f027c6f2fcdc430))


## v2.0.3 (2026-07-31)

### Bug Fixes

- **streaming**: Route on the real bin count, not a guessed one
  ([`3ad7c0a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3ad7c0abe21d286c7e49ef488e0a0f419fa3ee62))


## v2.0.2 (2026-07-31)

### Bug Fixes

- **streaming**: Widen CSR column indices and build the string indexes lazily
  ([`edf447a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/edf447a6a70868640238a9c6a2737f9ebb6c0b4c))


## v2.0.1 (2026-07-31)

### Bug Fixes

- **resampling**: Make tic_preserving actually preserve TIC
  ([`106f15e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/106f15e62c80d1ca107b48103178750c7b75cfb6))

### Documentation

- **handouts**: Mark the TIC finding as fixed
  ([`4c88657`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4c88657af0caf481c0c0cafba4900474d121b052))

- **handouts**: Report findings for the write-amplification investigation
  ([`6fd1798`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6fd1798f940a140e7e356c8f07682bc20922e4cc))

### Performance Improvements

- **imzml**: Stream the processed-mode raw mass axis build
  ([`b8562b4`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b8562b43c38d8bc250c026c5353f8c31e51b5277))

### Refactoring

- **resampling**: Share one TIC-preservation rule between both paths
  ([`e2a2b58`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e2a2b580445fc739360fe0029c3b04fe33ef7207))


## v2.0.0 (2026-07-31)

### Build System

- Drop Python 3.11 and upgrade the spatialdata cluster
  ([`0ef2263`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0ef2263e981cd91427bb284563c596ce0f572f75))

### Documentation

- Correct the anndata pandas-3 fix status
  ([`d33460e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d33460e7d8d05d5facff3a9c5cfbdba86959de28))

- Note that the anndata escape hatches work in combination on pandas 3
  ([`54c0393`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/54c0393556fa39547e7ceaa0cf919bcd4b173e88))

- Record the real anndata 0.13 prerequisites in the pin comment
  ([`951319f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/951319fa349441334c6de0690346a47c06594f47))

- **handouts**: Refresh handout E after the #1055 rebase
  ([`87209aa`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/87209aaef1bc6021e59807df3199e2244bbbc598))

### Testing

- Make tests a regular package so site-packages cannot shadow it
  ([`f68efee`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f68efee18780b266ed7e2b424c0cff3ea7af3c65))

### Breaking Changes

- Python 3.11 is no longer supported. The minimum is now 3.12, required by spatialdata 0.8.0 and
  anndata 0.13.


## v1.27.3 (2026-07-30)

### Bug Fixes

- **ci**: Mark the complexity monitor's subprocess import as reviewed
  ([`bfe811b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/bfe811b5a71e169b67a0cdc42a1cf01f3f54706c))

### Build System

- Check out LF line endings on every platform
  ([`04879ab`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/04879ab2dd1bfddae2837f536062635f0804d570))

- Make pyproject.toml the single source of truth for pydocstyle
  ([`eecabb2`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/eecabb2537fcd4bd3c18e739c68fc9ce1f48af42))

### Documentation

- **handouts**: Record how the toolchain-hygiene lane resolved
  ([`41d9c62`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/41d9c62639574b42d16946059585cecb2a191c79))

### Refactoring

- **types**: Drop the two no-any-return errors from a full mypy run
  ([`f207f8d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f207f8d22c1adbb25b41c3582c22190a31273139))


## v1.27.2 (2026-07-30)

### Bug Fixes

- **cli**: Retire the --optimize-chunks pass that never ran
  ([`1d365c0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1d365c04c2f4f02ec7bbbd59b48c33c03e649b4e))

### Documentation

- **handouts**: Add handout F and record the branch sweep
  ([`c62afc9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c62afc9ad1ee18963b8bf651288d1a21e9832b14))

- **handouts**: Record how the optimize-chunks lane resolved
  ([`a868b41`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a868b41001d3b683f3b53112dc8d02963e5e2270))

### Testing

- **streaming**: Cover the encoding attrs the PCS layout hand-writes
  ([`9786359`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/978635921bee796b7821dd22af565ebb958612d6))


## v1.27.1 (2026-07-30)

### Bug Fixes

- **spatialdata**: Coerce pandas 3 string dtypes to object on write
  ([`86ffb1d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/86ffb1d5dd0af817b02502f4f3ba0bd121098d66))

### Documentation

- Add handouts for the four parallel workstreams
  ([`70be229`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/70be229a0ff7cf989b840da308a6b12cb76f3708))

- **handouts**: Fold in findings from spatialdata PR #1055
  ([`2d0851a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2d0851a8c85df7888eec3afdc659c353d761772e))


## v1.27.0 (2026-07-30)

### Bug Fixes

- **cli**: Exit non-zero when conversion fails
  ([`1584f10`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1584f106af07875b812102af36ef693bf8815c8c))

- **convert**: Write through an extended-length path when the store is deep
  ([`f9c0199`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f9c019938fbeab1133efeb0fdcb6722400036caf))

- **converters**: Derive bin count from axis physics for FT-ICR and Orbitrap
  ([`20e39de`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/20e39defa1b0e87e3278a54d65362a03027544d8))

- **converters**: Reject unknown resampling method and axis type values
  ([`4840b7d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4840b7da5670b7357738858a60eb1eedcfa2979c))

- **converters**: Retry Zarr metadata renames blocked on Windows
  ([`af19db6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/af19db6b42a0cc9debf38e82a3f895f3597cb2dc))

- **resampling**: Align the ResamplingConfig reference_mz default with the CLI
  ([`de33301`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/de33301011d4e54af196e79326a728f33f122f7b))

- **resampling**: Emit Orbitrap and FT-ICR axes in ascending m/z order
  ([`40a191e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/40a191e4a1ed14a4ccabb335038b69b30819b0a0))

### Build System

- Make .flake8 the single source of truth for lint settings
  ([`e144f2d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/e144f2d3b626342ddd58d7986def874b5fe01dbb))

### Features

- **cli**: Add --version
  ([`b19f989`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b19f989ab7419ab1b4416b8c1431e61809fff50b))

### Refactoring

- **resampling**: Drop the dead axis-generator width and bins methods
  ([`c6bf58d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c6bf58d5b2035e4576389bd2f3731d66870aa221))

- **resampling**: Drop the unimplemented LINEAR_INTERPOLATION method
  ([`23f8f76`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/23f8f7687273db7ad5be1eeb128a3bab90522894))


## v1.26.0 (2026-07-30)

### Documentation

- Add tutorial and resampling pages, publish the example notebook
  ([`45b3680`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/45b3680549d82a37e918bfc35ba5f924239dc04a))

### Features

- **tools**: Add thyra-example-data synthetic dataset generator
  ([`6566a77`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/6566a7721ce7384dc81b385e9dd06f3587527cdd))


## v1.25.5 (2026-07-09)

### Bug Fixes

- **deps**: Add upper bounds so pip install lands on a working set
  ([#102](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/102),
  [`0210b0e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/0210b0ed55199b81b7947e8313e48d82da933492))


## v1.25.4 (2026-06-22)

### Bug Fixes

- **streaming**: Write PCS images via spatialdata and fail loudly on error
  ([#100](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/100),
  [`5347a76`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5347a76746406efa9fd838b1e673a3c10a5a68ec))


## v1.25.3 (2026-06-22)

### Bug Fixes

- **convert**: Revert RAM-aware auto-streaming threshold (#98)
  ([#99](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/99),
  [`8474134`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/847413481213c0a264b6ddd3c97ee170aea3bf41))


## v1.25.2 (2026-06-22)

### Bug Fixes

- **convert**: Make auto-streaming threshold RAM-aware
  ([#98](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/98),
  [`4e82aa3`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4e82aa3a890a211d585a7925723548ec4d392886))


## v1.25.1 (2026-06-22)

### Bug Fixes

- **deps**: Declare defusedxml as runtime dependency for Bruker reader
  ([#97](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/97),
  [`2bc4f86`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2bc4f86d87ff1d32c7c0f735f1826be511cc0b6b))


## v1.25.0 (2026-06-12)

### Bug Fixes

- **streaming**: Clean up temp storage on every convert() exit path
  ([#96](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/96),
  [`c56f0bb`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/c56f0bbff491b704f64e907e93db49bd1a347a91))

### Documentation

- Credit Nepsis Scriptorium and place logotype on docs landing
  ([`b6e629e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b6e629e890b9857c7b372982c0eaf244d1bef7e7))

- Switch brand assets from PNG to SVG
  ([`344e152`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/344e1524dafeb78e0cdea5c642173210b98d8b2b))

### Features

- **spatialdata**: Centralize image chunk policy as the sharding seam (foundation)
  ([#95](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/95),
  [`59eb93b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/59eb93b8bacb2dd5f8bf9feabb25439ee9ea53dc))


## v1.24.0 (2026-06-01)


## v1.23.0 (2026-05-19)

### Bug Fixes

- **resampling**: Permissive timsTOF instrument-name match
  ([`2a200db`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2a200db4571d8d3cf3d59a6a0fa108ab8906e6b9))

### Features

- **preview**: Add thyra.preview_msi metadata-only shim
  ([`2d06d1f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2d06d1f41e2cec63387b9e73c50e713a44c2fb68))

- **preview**: Metadata-only mode for BrukerReader (skip SDK init)
  ([`8f23ef7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/8f23ef778f0084d4cf99f849a0f97120cd694f7e))

### Performance Improvements

- **preview**: Skip SUM(NumPeaks) scan in metadata_only mode
  ([`ac3f214`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ac3f21495c26c27138d185e7b08e30527b192f29))


## v1.22.0 (2026-05-06)

### Bug Fixes

- Align global coordinate system across image and shapes
  ([#93](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/93),
  [`36938e7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/36938e7facec910b9be095f60608931001f3e8a9))

### Documentation

- Document the coordinate-system contract
  ([#93](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/93),
  [`36938e7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/36938e7facec910b9be095f60608931001f3e8a9))

### Features

- Unified "global" coordinate-system contract for produced zarrs
  ([#93](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/93),
  [`36938e7`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/36938e7facec910b9be095f60608931001f3e8a9))


## v1.21.0 (2026-05-04)

### Bug Fixes

- Bruker region selection, pixel size, and size estimator bugs
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))

- Cast function_types dict keys to string for zarr serialization
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))

- Compute size estimator bins from real resampling axis
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))

- Drop empty pixel rows from obs when polygon != bbox
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))

- Prefer .mis Raster over BeamScanSize for pixel size
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))

### Features

- Accept .mis Area Names on --region; surface mapping
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))

### Testing

- Attach handler directly to module logger for log capture
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))

- Capture log via root logger to fix CI flake
  ([#92](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/92),
  [`f4177d5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f4177d5f13d9d01cc585f95f91d80ce73285d655))


## v1.20.3 (2026-03-24)

### Performance Improvements

- Vectorise _create_coordinates_dataframe with numpy instead of Python loop
  ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))

### Refactoring

- Clean up convert.py and align flake8 line length with black
  ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))

- Code quality improvements ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))

- Normalise resampling config to ResamplingConfig at init, remove isinstance branching
  ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))

- Remove duplicate _suppress_upstream_warnings from streaming_converter
  ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))

- Remove hardcoded path, clean up type ignores, delete dead integration test
  ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))

### Testing

- Add unit tests for MSIRegistry format detection and registration
  ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))

- Clean up test suite - remove dead tests, mark integration, add unit tests
  ([#86](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/86),
  [`7eeaf40`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7eeaf40a18d8463df678b49106420ff4d47f44eb))


## v1.20.2 (2026-03-21)

### Bug Fixes

- Compute bounding box from all points in polygon Area definitions
  ([#85](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/85),
  [`76741a5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76741a5bf12c12b24ab7d62e450767078ff3d9db))


## v1.20.1 (2026-03-17)

### Bug Fixes

- Iterate actual frame IDs from MaldiFrameInfo instead of assuming sequential 1..N
  ([#83](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/83),
  [`91642cb`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/91642cbdca502933b3c76f04210f8c53dcc87e36))

- Pass per-region avg spectrum through COO path
  ([#83](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/83),
  [`91642cb`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/91642cbdca502933b3c76f04210f8c53dcc87e36))

- Pass per-region avg spectrum through COO path data structures
  ([#83](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/83),
  [`91642cb`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/91642cbdca502933b3c76f04210f8c53dcc87e36))


## v1.20.0 (2026-03-11)

### Features

- Store thyra_version in essential_metadata
  ([#82](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/82),
  [`7c309e2`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/7c309e215701d5b26bb85bc1282010077cc749c3))


## v1.19.0 (2026-03-10)

### Bug Fixes

- Extract region accumulation helpers to reduce complexity
  ([#81](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/81),
  [`159494e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/159494eb9cbdf518bfa69638142ab24ff130fbd6))

### Features

- Compute and store per-region mean spectrum for multi-region datasets
  ([#81](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/81),
  [`159494e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/159494eb9cbdf518bfa69638142ab24ff130fbd6))

- Per-region mean spectrum for multi-region datasets
  ([#81](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/81),
  [`159494e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/159494eb9cbdf518bfa69638142ab24ff130fbd6))


## v1.18.2 (2026-03-10)

### Bug Fixes

- Update Bruker SDK binaries to support TSF/MALDI on Linux
  ([#80](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/80),
  [`b629c0a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b629c0a81806c3e1865d31d7339ba833d7feb037))

### Documentation

- Add Bruker SDK license and attribution for bundled binaries
  ([#80](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/80),
  [`b629c0a`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b629c0a81806c3e1865d31d7339ba833d7feb037))


## v1.18.1 (2026-03-10)

### Bug Fixes

- Prevent duplicate PyPI publish on concurrent release runs
  ([`40884a6`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/40884a68f6106f43e8640004b8fc44840e0f257a))

### Documentation

- Add prominent documentation links to top of README
  ([`b58f27b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/b58f27b7bc2f80f1c0b95ae581540acf23e1225e))


## v1.18.0 (2026-03-10)

### Bug Fixes

- Correct changelog dates, dark mode, nav tabs, mypy version
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Dark mode admonitions, navigation polish, mypy version
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Docs review sweep - accuracy, mobile, and packaging fixes
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Final docs sweep - version gap note, obs columns, kwargs type
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Pin mkdocs <2 and change streaming default to auto
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Resolve tab visibility and layout issues in docs theme
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

### Code Style

- Brand admonition colours for note, tip, info, and warning
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Clean tab bar beneath gradient header
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

### Documentation

- Add MkDocs Material documentation site
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Complete API reference with metadata, resampling, and registry
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

- Comprehensive documentation overhaul
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))

### Features

- Apply brand colour scheme and typography to docs
  ([#79](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/79),
  [`a2d662c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/a2d662c59d9dfe67cd713ca095ca1997c3307687))


## v1.17.2 (2026-03-10)

### Bug Fixes

- Add region_number to obs in streaming and 3D converters
  ([`3dea7ca`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/3dea7caf6c07713694ae8daa95dff3d4b414133b))


## v1.17.1 (2026-03-09)

### Bug Fixes

- Store region info as JSON to preserve dict structure in zarr
  ([`49d674e`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/49d674e5e72a23c4700a6efdcb5721dd9ee87cb4))


## v1.17.0 (2026-03-09)

### Features

- Include area names from .mis file in region info output
  ([`2c34961`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/2c34961a51ecc9f12ab2e783136fc864022611d9))


## v1.16.0 (2026-03-04)

### Bug Fixes

- Correct multi-brain optical alignment for shared TIFF slides
  ([#78](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/78),
  [`77fed1d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/77fed1de8edc6129a9fb6908cfc3b928810529ec))

### Features

- Interactive dataset selection, grouped CLI help, resample default
  ([#78](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/78),
  [`77fed1d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/77fed1de8edc6129a9fb6908cfc3b928810529ec))

- Multi-brain alignment fix and CLI improvements
  ([#78](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/78),
  [`77fed1d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/77fed1de8edc6129a9fb6908cfc3b928810529ec))


## v1.15.1 (2026-02-26)

### Bug Fixes

- Code quality sweep - mypy, logging, asserts, zarr consolidation
  ([#77](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/77),
  [`fd51e6f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fd51e6f8989617a664e9f911502e1d101dfa28f9))


## v1.15.0 (2026-02-25)

### Features

- Multi-region support, optical alignment fixes, and image scaling
  ([#76](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/76),
  [`80c0d0b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/80c0d0bf89d9cdf7420d6f0266c1448e8ecabece))

- Optical alignment transforms, multi-region support, and streaming fixes
  ([#76](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/76),
  [`80c0d0b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/80c0d0bf89d9cdf7420d6f0266c1448e8ecabece))

- Optical alignment, multi-region support, and streaming fixes
  ([#76](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/76),
  [`80c0d0b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/80c0d0bf89d9cdf7420d6f0266c1448e8ecabece))

### Refactoring

- Extract _resolve_imaging_bounds to reduce complexity
  ([#76](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/76),
  [`80c0d0b`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/80c0d0bf89d9cdf7420d6f0266c1448e8ecabece))


## v1.14.1 (2026-02-18)

### Bug Fixes

- Resolve all 287 mypy type errors across codebase
  ([#65](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/65),
  [`899d81f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/899d81f499fb1218e46fd94a7cf58b22c3768cdf))


## v1.14.0 (2026-02-13)

### Bug Fixes

- **ci**: Fix release workflow to properly detect and publish new versions
  ([`76f9bb0`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/76f9bb08ed26fccd99c5e7fb6bbdf1c53e3546ce))

### Documentation

- Update README with Waters .raw format support
  ([#73](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/73),
  [`d372d3c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d372d3cac6ad8d573eb9f80ef26c96acaf51900b))

### Features

- Add Waters .raw MSI reader with MassLynx native library support
  ([#73](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/73),
  [`d372d3c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d372d3cac6ad8d573eb9f80ef26c96acaf51900b))

### Refactoring

- Reduce cyclomatic complexity in main() and _scan_all_ms_spectra
  ([#73](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/73),
  [`d372d3c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d372d3cac6ad8d573eb9f80ef26c96acaf51900b))

### Testing

- Add comprehensive unit tests for Waters reader
  ([#73](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/73),
  [`d372d3c`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d372d3cac6ad8d573eb9f80ef26c96acaf51900b))


## v1.13.0 (2026-01-24)

### Features

- Add CLI support and tests for intensity threshold
  ([#71](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/71),
  [`ab1dfe4`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ab1dfe4f9fc9f81c7d78d7c83ddd17c4c534d917))

- Move intensity threshold filtering to reader level
  ([#71](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/71),
  [`ab1dfe4`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/ab1dfe4f9fc9f81c7d78d7c83ddd17c4c534d917))

- Strategy pattern for instrument detection and continuous mode optimization
  ([#72](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/72),
  [`74c1f29`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/74c1f29b8d4dbdfa8a220ca800d5f7ed98fbc181))


## v1.12.1 (2026-01-23)

### Bug Fixes

- Lower PCS threshold from 50 GB to 30 GB for memory efficiency
  ([`74f6700`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/74f6700be667408b07cef2e9f3b78bcb3647a5a8))


## v1.12.0 (2026-01-23)

### Bug Fixes

- Support datasets with >2.1 billion non-zeros in streaming converter
  ([`f111ed8`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/f111ed835dd4d34ee0d4c7e44b4a8412e687f99d))


## v1.11.1 (2026-01-23)

### Bug Fixes

- Handle ResamplingConfig dataclass in streaming converter
  ([`abb9d06`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/abb9d061a683be4355bb879a99fbb4dabd0a5d46))


## v1.11.0 (2026-01-23)

### Features

- Add streaming parameter to convert_msi API
  ([#70](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/pull/70),
  [`37c7d2d`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/37c7d2df313eea358873312aa51c6fe6fc61b930))


## v1.10.0 (2026-01-23)

### Bug Fixes

- Correct release workflow YAML syntax and job dependencies
  ([`5ccf1ec`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/5ccf1ec66c3f28a4f7bdc068c738ccd08a03df01))

### Code Style

- Apply black formatting to streaming converter
  ([`1432d27`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/1432d277270dc936289d215980b78e7014db1dc4))

### Features

- Add streaming converter for memory-efficient large dataset conversion
  ([`55f7d42`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/55f7d4294d133a10f0281afe2bba49e3ee93a880))

- Add streaming converter for memory-efficient large dataset conversion
  ([`fd7acf5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/fd7acf5a2aedcf31855f7dc7d39f962dc5e2e4a1))

- Implement no-cache CSC streaming for memory-efficient large dataset conversion
  ([`4bac2d1`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/4bac2d1560349bee46dbc0076fddf5a9384a3391))

### Refactoring

- Reduce _get_mass_range_complete complexity from 13 to ~5
  ([`94bcc95`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/94bcc952b90eafd95afd7fd5d67e7c9bacdeba1b))

- Reduce _stream_build_coo complexity from 16 to ~7
  ([`69b5ba9`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/69b5ba92806d7b94c4fb3644039f2e641c520eac))

- Remove dead code (zero_copy parameter and _convert_with_scipy)
  ([`d6affd5`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/d6affd520d186fc1e4f21ae97fa20a1ca10d4f68))

- Streamline streaming converter code
  ([`29a834f`](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/commit/29a834fa9b1cfaccfbc14ba08168a8724e8faf5c))


## v1.9.0 (2025-12-15)

- Initial Release
