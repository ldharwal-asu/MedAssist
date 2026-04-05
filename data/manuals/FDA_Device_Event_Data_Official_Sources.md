# FDA Device Event Data Official Sources

This note records official FDA sources relevant to medical-device troubleshooting research for MedAssist Edge.

## Current FDA platform

- FDA Adverse Event Monitoring System (AEMS)
- Official FDA overview URL:
  `https://www.fda.gov/safety/fda-adverse-event-monitoring-system-aems`

AEMS is FDA's newer unified adverse-event monitoring platform. It consolidates several reporting workflows across FDA-regulated product categories, including medical devices.

## Legacy / related device-event search

- MAUDE search endpoint:
  `https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfmaude/search.cfm`

MAUDE remains useful for finding historical device-event narratives, error patterns, and failure reports connected to medical devices.

## How MedAssist Edge should use FDA event data

- Use FDA event data as supplemental troubleshooting evidence.
- Do not treat event reports as equivalent to manufacturer service manuals.
- Prefer device manuals, IFUs, maintenance workbooks, and official technical documents as primary troubleshooting sources.
- Use FDA event narratives to enrich symptom language, recurring failure terms, and field-issue examples.

## Practical X-ray workflow

For X-ray systems, search FDA event sources with:

- manufacturer names such as `Siemens`, `Siemens Healthineers`
- device family terms such as `radiography`, `x-ray`, `digital radiography`
- known symptoms such as `no image`, `generator fault`, `tube`, `detector`, `error code`
