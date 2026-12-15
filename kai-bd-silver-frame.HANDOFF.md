# Compass 04 · Silver Dragon (GPT)

Goal: make the first solo portrait a finer, testable three-view design without changing the sector encoder or writing a disc. Tested integration `3811fc6` (reviewed generator `b090958` plus artwork and docs); this receipt adds no executable changes.

- [x] 14 tests passed: `python -m pytest -q test_silver04.py test_compass03.py test_postdc_channel.py`.
- [x] Rebuilt the framed eye band and compared it byte-for-byte with band 90 of the 163-band Plate v1. Checked static/optical duty across the full pattern and independently checked phase ranks on 11,808 sampled apertures. [Digests and limits](docs/silver04.md).
- [x] Checked the clipped silhouette, all three intended views and the diagram. Reference study sampled the eye line, not all marks or physical media.

Outstanding: full user-sector image verification is separate from this generator release. Physical contrast, angular selection, useful gray levels and 3D relief are unverified. Not burn authorization.
