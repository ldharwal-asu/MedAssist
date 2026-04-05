# MedAssist Edge Source Guide

Use this as the collection order for Phase 1. Do not start by hoarding hundreds of PDFs. Start with 3 to 8 documents that are tightly related to the device families you want to demo.

## Best First Uploads

1. WHO maintenance and specification guides
2. Public manufacturer operator manuals / IFUs for the exact device family
3. Troubleshooting guides or service notes from hospital/biomed communities
4. FDA adverse event records only as supplemental evidence, not as the main manual source

## Recommended Starter Sources

### WHO

- WHO user guide for technical specifications:
  `https://www.who.int/publications/m/item/user-guide-who-technical-specification-for-medical-devices`
- Direct PDF currently downloaded into `data/manuals`:
  `WHO_User_Guide_Technical_Specification_for_Medical_Devices.pdf`

### Siemens Healthineers

- Document Library:
  `https://www.siemens-healthineers.com/en-us/support-documentation/online-services/document-library`

### FDA device events

- FDA AEMS overview:
  `https://www.fda.gov/safety/fda-adverse-event-monitoring-system-aems`
- FDA announced the unified AEMS platform on March 11, 2026:
  `https://www.fda.gov/news-events/press-announcements/fda-launches-new-adverse-event-look-tool`
- Legacy/related MAUDE search endpoint:
  `https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfmaude/search.cfm`

## What To Download Next

Pick one device family and stay narrow:

- X-ray demo:
  Siemens Healthineers imaging manuals + WHO maintenance docs
- Patient monitor demo:
  Philips / GE / Drager public manuals + WHO maintenance docs
- Infusion pump demo:
  Baxter / BD / ICU Medical public manuals + WHO maintenance docs

## Practical Rule

For the first polished demo, index:

- 1 WHO general maintenance/specification guide
- 2 to 4 manuals from one manufacturer or one device family
- 1 troubleshooting or adverse-event source for failure examples

That gives better retrieval quality than mixing unrelated device categories too early.
