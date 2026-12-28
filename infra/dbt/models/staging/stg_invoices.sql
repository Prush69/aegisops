SELECT
    id AS invoice_id,
    tenant_id,
    customer_id,
    CAST(amount AS DECIMAL(12, 2)) AS amount_usd,
    LOWER(TRIM(status)) AS status,
    issued_at
FROM {{ source('raw_aegisops', 'invoices') }}
WHERE tenant_id IS NOT NULL
  AND amount >= 0
