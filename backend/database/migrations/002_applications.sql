-- Step B5: application drafts made by the agent, waiting for the user's approval.
-- Run once in Supabase: SQL Editor -> New query -> paste -> Run.

create table if not exists public.applications (
    id               uuid primary key default gen_random_uuid(),
    user_id          uuid        not null references auth.users(id) on delete cascade,
    job_url          text,
    job_title        text,
    match_percentage double precision,
    ats_score        double precision,
    bullets          jsonb       not null default '[]'::jsonb,   -- only claim-checked (supported) bullets
    cover_letter     text,
    status           text        not null default 'pending_approval'
                     check (status in ('pending_approval', 'approved', 'rejected')),
    trace            jsonb       not null default '[]'::jsonb,   -- the agent's step log
    created_at       timestamptz not null default now(),
    decided_at       timestamptz
);

create index if not exists applications_user_created_idx on public.applications (user_id, created_at desc);

-- Users can read only their own drafts. The backend writes with the service-role key and always filters by
-- user_id itself, so one user can never approve another user's draft.
alter table public.applications enable row level security;
drop policy if exists "Users read own applications" on public.applications;
create policy "Users read own applications" on public.applications
    for select to authenticated using (auth.uid() = user_id);
