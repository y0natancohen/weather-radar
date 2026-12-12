# Can the hourly regional forecast add rain guidance at Coast?

**Decision: hold for gridded INCA access.** The receipt archive through December 12 at 21:22 UTC contained eight source families, including 519 GFS revisions. It contained zero INCA revisions. The frozen historical feature panel also contained GFS as its numerical forecast. Its precipitation observations are verifying gauge data. Neither archive supplied an issue-matched INCA precipitation forecast at Coast or offshore. There were zero eligible pairs for estimation or verification at +15, +30 or +60. The experiment yields no Brier score, misses or false alarms for the candidate.

The IMS hourly city XML is accessible without requesting the grid. We inspected the file issued at 22:27 Israel time on December 12. Its 790 hourly entries at ten sites contained valid time, temperature, relative humidity, wind direction and wind speed. The file had no precipitation field and included neither a Coast nor an offshore target. This conclusion applies to the inspected vintage. The source page calls the hourly feed isr_cities_1hr.xml and links to IMS_001.xml. [IMS hourly city feed documentation](https://ims.gov.il/en/CurrentDataXML) · [Current XML download](https://ims.gov.il/sites/default/files/ims_data/xml_files/IMS_001.xml)

IMS separately lists an hourly 1 km gridded INCA forecast with a 72-hour horizon. The provider requires a signed terms-of-use form to grant access and describes a rolling month of availability. To test skill, acquire the gridded precipitation variable, its accumulation interval, original issue time and publication/receipt evidence at Coast and offshore. The public city feed cannot supply the registered comparison. [IMS radar and model products](https://ims.gov.il/en/node/179?parm=1613692800608602eff80b94ed)

## Reproduce the inventory

Use the Phase 47 panel and the matching saved public XML vintage identified by SHA-256 in the results. The live download changes when IMS publishes another forecast. The source counts in receipt-inventory.json came from grouping source records by source in the local operational revision table at the snapshot cutoff. They contain no individual observations.

~~~sh
uv run --locked python research/55-inca/inventory.py "$RADAR_CACHE/47/panel.npz" "$IMS_HOURLY_XML" research/55-inca/receipt-inventory.json
~~~

[Protocol](PROTOCOL.md) · [Machine-readable evidence](scores.json) · [Receipt counts](receipt-inventory.json)

[Reproduction script](REPLAY.md) · [Standalone evidence report](report.html)
