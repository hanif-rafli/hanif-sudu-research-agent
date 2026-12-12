# Warehouse Management System (WMS) Operations

## Core Warehouse Workflows
A Warehouse Management System (WMS) controls physical inventory storage and material movement inside distribution centers and factory warehouses. Core workflows include inbound receiving and quality inspection, directed put-away into bin locations, real-time lot and serial-number tracking, inventory allocation using FIFO (First-In, First-Out) or FEFO (First-Expired, First-Out) rules, wave or batch order picking, packing verification, and outbound carrier dispatch.

## Key Performance Indicators (KPIs)
Warehouse operational efficiency is commonly evaluated using five measurable metrics:
- **Order Fill Rate:** Percentage of customer or production-line orders fulfilled completely on the first shipment without backorders (target typically above 98%).
- **Inventory Accuracy:** Agreement between physical cycle counts and system-recorded bin balances (target above 99% to prevent stockouts and line stoppages).
- **Dock-to-Stock Time:** Elapsed hours from inbound truck arrival at receiving to inventory availability in put-away bins (high-performing facilities target under 2 to 4 hours).
- **Order Picking Accuracy:** Percentage of picked lines containing the exact SKU, lot, and quantity specified on the pick list (target above 99.5%).
- **Inventory Turnover:** Ratio of cost of goods sold to average inventory value over a period, measuring capital efficiency.

## Stock Synchronization and Exception Modes
Operational disruptions frequently occur when WMS inventory records diverge from ERP availability or shop-floor consumption:
- **Phantom Inventory:** Unrecorded scrap, damaged pallets, or mis-scanned transfers cause ERP to promise stock that does not exist in the physical bin.
- **Receiving Document Mismatches:** Discrepancies between supplier packing lists, Bills of Lading (BL), and Shipping Instructions (SI) stall goods receipt posting and inflate dock-to-stock time.
- **Production Line Staging Delays:** Late material replenishment requests between MES work orders and WMS forklift pick queues trigger unplanned machine starvation on the shop floor.
