SELECT
    tenant_id,
    customer_id,
    COUNT(DISTINCT invoice_id) AS invoice_count,
    SUM(CASE WHEN status = 'paid' THEN amount_usd ELSE 0 END) AS paid_revenue_usd,
    SUM(amount_usd) AS gross_billed_usd
FROM {{ ref('stg_invoices') }}
GROUP BY tenant_id, customer_id
