# Final eight-week fallback archive

The fixed 2 February–29 March 2025 window has 185 of 223 complete nine-frame cases (83.0%), with at least one complete case on every one of the 56 dates. Of 2,007 core files, 1,939 passed validation, 39 used an unsupported format and 29 returned HTTP 404. File hashes were checked at freeze. The test must still check the registered minimum number of wet days.

For the supplemental +20/+25-minute test, 215 of 223 origins have both future targets. Of 446 files, 435 passed validation, five were unsupported and six returned HTTP 404. Applying both core and supplemental completeness rules leaves **182 of 223 paired origins (81.6%)** across 56 calendar dates. The archived radar cannot reconstruct the time a forecast was delivered to a user.

| Manifest | SHA-256 |
|---|---|
| [Core](manifest.json) | `1e1ee720ebd912b28eeb1b0393849f0fa1738b7ee3b9ce80b9f1540bf15be175` |
| [Supplemental](supplemental-manifest.json) | `357476bcbb5e58eaab69eadcdd87f678ef90701ad7e8788072feb1a096ce39ae` |

[Calendar registration and fallback trigger](REGISTRATION.md)
