-- Initial schema for Earnings-Report Analyst (M0)

create extension if not exists vector with schema extensions;
create extension if not exists pg_trgm with schema extensions;

create table public.company (
    slug text primary key,
    name text not null,
    ticker text,
    created_at timestamptz not null default now()
);

create table public.document (
    id uuid primary key default gen_random_uuid(),
    company_slug text not null references public.company(slug) on delete restrict,
    doc_name text not null unique,
    doc_type text not null,
    fiscal_year integer,
    fiscal_quarter integer,
    source text not null default 'financebench',
    sha256 text not null unique,
    page_count integer not null check (page_count >= 0),
    pdf_path text not null,
    parse_raw_path text,
    parse_tier text,
    parsed_at timestamptz,
    created_at timestamptz not null default now()
);

create table public.page (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null references public.document(id) on delete cascade,
    page_number integer not null check (page_number >= 1),
    markdown text not null default '',
    width double precision,
    height double precision,
    unique (document_id, page_number)
);

create table public.chunk (
    id uuid primary key default gen_random_uuid(),
    page_id uuid not null references public.page(id) on delete cascade,
    document_id uuid not null references public.document(id) on delete cascade,
    chunk_index integer not null default 0,
    chunk_type text not null,
    section_path text not null default '',
    content text not null,
    contextual_header text not null default '',
    bboxes jsonb not null default '[]'::jsonb,
    embedding extensions.vector(1024),
    token_count integer not null default 0 check (token_count >= 0),
    created_at timestamptz not null default now()
);

create table public.query_log (
    id uuid primary key default gen_random_uuid(),
    question text not null,
    plan jsonb,
    answer text,
    grounding jsonb,
    latency_ms double precision,
    cost_usd numeric(12,6),
    created_at timestamptz not null default now()
);

create table public.citation (
    query_id uuid not null references public.query_log(id) on delete cascade,
    chunk_id uuid not null references public.chunk(id) on delete cascade,
    rank integer not null check (rank >= 1),
    primary key (query_id, chunk_id, rank)
);

create table public.eval_run (
    id uuid primary key default gen_random_uuid(),
    config_name text not null,
    config jsonb not null default '{}'::jsonb,
    git_sha text,
    summary_metrics jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create table public.eval_result (
    id uuid primary key default gen_random_uuid(),
    run_id uuid not null references public.eval_run(id) on delete cascade,
    financebench_id text not null,
    predicted_answer text,
    correct boolean,
    page_recall_at_5 double precision,
    citation_precision double precision,
    latency_ms double precision,
    cost_usd numeric(12,6),
    created_at timestamptz not null default now(),
    unique (run_id, financebench_id)
);

-- Indexes
create index document_company_year_type_idx on public.document (company_slug, fiscal_year, doc_type);
create index chunk_document_id_idx on public.chunk (document_id);
create index chunk_page_id_idx on public.chunk (page_id);
create index chunk_embedding_hnsw_idx on public.chunk using hnsw (embedding extensions.vector_cosine_ops);
create index citation_chunk_id_idx on public.citation (chunk_id);
create index eval_result_run_id_idx on public.eval_result (run_id);
create index query_log_created_at_idx on public.query_log (created_at desc);
create index eval_run_created_at_idx on public.eval_run (created_at desc);

-- Security: RLS enabled on all tables; revoke direct access from browser roles
alter table public.company enable row level security;
alter table public.document enable row level security;
alter table public.page enable row level security;
alter table public.chunk enable row level security;
alter table public.query_log enable row level security;
alter table public.citation enable row level security;
alter table public.eval_run enable row level security;
alter table public.eval_result enable row level security;

revoke all on table public.company from anon, authenticated;
revoke all on table public.document from anon, authenticated;
revoke all on table public.page from anon, authenticated;
revoke all on table public.chunk from anon, authenticated;
revoke all on table public.query_log from anon, authenticated;
revoke all on table public.citation from anon, authenticated;
revoke all on table public.eval_run from anon, authenticated;
revoke all on table public.eval_result from anon, authenticated;

-- Private storage bucket for PDFs, raw parse JSON, and bm25s index
insert into storage.buckets (id, name, public)
values ('filings', 'filings', false)
on conflict (id) do nothing;
