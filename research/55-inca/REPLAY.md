# Reproduce the evaluation

From the repository root, restore the research script with the command below, then follow the command in the findings. The script is included verbatim for audit.

~~~sh
sed -n '/^```python$/,/^```$/p' research/55-inca/REPLAY.md | sed '1d;$d' > research/55-inca/inventory.py
~~~

```python
"""Inventory two forecast archives and the downloaded IMS hourly city XML."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def inventory(panel, xml, receipts):
    body = xml.read_bytes()
    root = ET.fromstring(body)
    if root.tag != "HourlyLocationsForecast":
        raise ValueError("Unrecognized hourly city product")
    locations = root.findall("Location")
    forecasts = [f for place in locations for f in place.findall("LocationData/Forecast")]
    if not forecasts:
        raise ValueError("No hourly forecasts")
    with np.load(panel) as data:
        panel_fields = sorted(data.files)
    source_counts = dict(json.loads(receipts.read_text())["sources"])
    return {
        "city_product": {
            "issue_time_as_published": root.findtext("Identification/IssueDateTime"),
            "locations": [p.findtext("LocationMetaData/LocationName") for p in locations],
            "forecast_rows": len(forecasts),
            "fields": sorted({e.tag for forecast in forecasts for e in forecast}),
            "xml_sha256": hashlib.sha256(body).hexdigest(),
        },
        "historical_panel_fields": panel_fields,
        "panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
        "receipt_counts_by_source": source_counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("panel", "xml", "receipts"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.panel, args.xml, args.receipts), indent=2))
```
