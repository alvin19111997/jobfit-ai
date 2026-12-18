-- Step B4: resume chunks with embeddings for grounded tailoring (RAG).
-- Run once in Supabase: SQL Editor -> New query -> paste -> Run.

create extension if not exists vector;

create table if not exists public.resume_chunks (
    id          text primary key,                 -- res_<resume_id>_<n>
    resume_id   text        not null,             -- hash of user id + resume text
    user_id     uuid        not null references auth.users(id) on delete cascade,
    section     text        not null,             -- summary | experience | project | skills | education | certifications
    content     text        not null,
    embedding   vector(768) not null,             -- jobfit-mpnet (all-mpnet-base-v2 size)
    created_at  timestamptz not null default now()
);

create index if not exists resume_chunks_resume_idx on public.resume_chunks (resume_id);

-- Row-level security: users can read only their own chunks. The backend writes with the service-role key.
alter table public.resume_chunks enable row level security;
drop policy if exists "Users read own chunks" on public.resume_chunks;
create policy "Users read own chunks" on public.resume_chunks
    for select to authenticated using (auth.uid() = user_id);

-- Top-k chunks of one resume by cosine similarity (<=> is cosine distance in pgvector).
-- A resume has ~10-20 chunks, so an exact scan is fast; add an HNSW index if this table grows large.
create or replace function public.match_resume_chunks(
    query_embedding vector(768),
    p_resume_id     text,
    match_count     int default 3
)
returns table (id text, section text, content text, similarity float)
language sql stable
as $$
    select c.id, c.section, c.content, 1 - (c.embedding <=> query_embedding) as similarity
    from public.resume_chunks c
    where c.resume_id = p_resume_id
    order by c.embedding <=> query_embedding
    limit match_count;
$$;
