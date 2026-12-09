alter table public.query_log
    add column if not exists calculations jsonb not null default '[]'::jsonb,
    add column if not exists insufficient_evidence boolean not null default false;
