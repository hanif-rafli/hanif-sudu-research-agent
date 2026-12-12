# Manufacturing Execution System (MES) and Shop-Floor Operations

## Role in the ISA-95 Stack
A Manufacturing Execution System (MES) operates at Level 3 of the ISA-95 standard, bridging Level 4 business planning (ERP) and Level 2 shop-floor automation (PLCs, SCADA, and sensors). MES dispatches production work orders to specific lines or work centers, enforces standard operating procedures, tracks work-in-progress (WIP) genealogy by serial or batch number, records operator labor and quality inspection results, and logs machine downtime events with reason codes.

## OEE Formula and Benchmarks
Overall Equipment Effectiveness (OEE) is the primary manufacturing productivity metric tracked by MES platforms. It is computed as the product of three ratios:
- **Availability:** `Run Time / Planned Production Time` (captures unplanned stops, equipment breakdowns, and changeover losses).
- **Performance:** `(Ideal Cycle Time * Total Count) / Run Time` (captures slow cycles and minor idling stops).
- **Quality:** `Good Count / Total Count` (captures defects, rework, and startup rejects).
- **OEE Formula:** `OEE = Availability * Performance * Quality`.

Industry reference benchmarks place typical discrete manufacturing plants between **60% and 70% OEE**, strong operational plants around **75% to 80%**, and **world-class manufacturing at 85% OEE** (commonly represented as 90% Availability, 95% Performance, and 99.9% Quality).

## ERP-to-MES Bidirectional Integration
Effective ERP-to-MES integration replaces manual paper travelers and spreadsheet re-entry with automated event exchange:
- **Downstream (ERP -> MES):** Releases production orders, BOM revisions, routing steps, and scheduled due dates.
- **Upstream (MES -> ERP):** Reports real-time completed quantities, scrap counts, raw-material backflushing, actual labor hours, and quality hold statuses.
- **Integration Impact:** Automated bidirectional synchronization improves production costing accuracy, exposes bottleneck work centers during the active shift rather than days later, and eliminates manual clerical transcription errors.
