-- Pagination cursors carry millisecond timestamps (JavaScript dates). Storing microseconds made
-- page boundaries skip rows, so sort columns now use the same precision as the cursors.
ALTER TABLE projects ALTER COLUMN created_at TYPE timestamptz(3);
ALTER TABLE jobs ALTER COLUMN created_at TYPE timestamptz(3);
ALTER TABLE assets ALTER COLUMN created_at TYPE timestamptz(3);
