-- Example analytics queries for LoanLens (SQLite). Run against instance/loanxai.db:
--   sqlite3 instance/loanxai.db < sql/example_queries.sql

-- Applications and approval rate by loan category (decided applications only)
SELECT loan_category,
       COUNT(*) AS decided,
       SUM(officer_decision = 'approved') AS approved,
       ROUND(100.0 * SUM(officer_decision = 'approved') / COUNT(*), 1) AS approval_pct
FROM application
WHERE status IN ('approved', 'rejected')
GROUP BY loan_category;

-- Applications per workflow status
SELECT status, COUNT(*) AS n FROM application GROUP BY status ORDER BY n DESC;

-- Officer overrides of the model recommendation, per officer
SELECT u.name AS officer, COUNT(*) AS overrides
FROM application a JOIN user u ON u.id = a.officer_id
WHERE a.is_override = 1
GROUP BY u.id ORDER BY overrides DESC;

-- Average model probability by final officer decision
SELECT officer_decision, ROUND(AVG(probability), 3) AS avg_probability, COUNT(*) AS n
FROM application WHERE officer_decision IS NOT NULL
GROUP BY officer_decision;

-- Audit trail for one application (change the id)
SELECT e.created_at, COALESCE(u.name, 'system') AS actor, e.action, e.note
FROM audit_event e LEFT JOIN user u ON u.id = e.actor_id
WHERE e.application_id = 1
ORDER BY e.created_at;
