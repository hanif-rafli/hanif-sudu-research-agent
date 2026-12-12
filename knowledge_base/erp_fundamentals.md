# Enterprise Resource Planning (ERP) Fundamentals

## Core Functional Modules
Enterprise Resource Planning (ERP) systems serve as the system of record for enterprise-level business operations across manufacturing and distribution organizations. Core modules typically include financial accounting and general ledger management, procurement and supplier purchase orders, sales order management, customer billing, master production scheduling (MPS), material requirements planning (MRP), and enterprise inventory valuation.

## Data Ownership Boundaries
Within the ISA-95 enterprise-control hierarchy, ERP operates at Level 4 (business planning and logistics). ERP defines what products must be manufactured, target quantities, delivery due dates, and financial cost centers. It does not execute real-time machine control or millisecond telemetry collection; instead, it consumes aggregated production yields, material consumption totals, and shipment confirmations from Level 3 execution systems (MES and WMS).

## Common Integration Bottlenecks
Mid-sized and large manufacturers frequently experience operational latency at ERP boundaries due to four recurring bottlenecks:
- **Batch Synchronization Delays:** End-of-shift or nightly CSV/EDI batch uploads leave ERP inventory and order-status tables hours behind actual floor or warehouse activity.
- **Manual Exception Reconciliation:** Quantity variances, short shipments, scrap adjustments, and supplier invoice mismatches often require staff to cross-check PDFs, spreadsheets, and email threads manually before posting ERP journal adjustments.
- **Master Data Drift:** Inconsistent SKU identifiers, unit-of-measure conversions (for example, cartons versus kilograms), and bill-of-materials (BOM) revisions across ERP, MES, and WMS cause posting rejections and stock discrepancies.
- **High-Volume Repetitive Entry:** Routine tasks such as order acknowledgement, purchase-order status tracking, and shipping-document verification consume significant operations staff capacity.
