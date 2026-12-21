-- Saved chat history for the Streamlit app (run once in Supabase: SQL Editor > New query).
-- Each row is one question and answer. Row-level security lets a signed-in user
-- read, add and delete only their own rows.
create table if not exists public.chats (
  id bigint generated always as identity primary key,
  user_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  conversation_id uuid not null,
  question text not null,
  answer text,
  answer_md text not null,
  sources jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now()
);

create index if not exists chats_user_conv_idx on public.chats (user_id, conversation_id, created_at);

alter table public.chats enable row level security;
grant select, insert, delete on public.chats to authenticated;

create policy "Users read their own chats" on public.chats
  for select to authenticated using ((select auth.uid()) = user_id);
create policy "Users add their own chats" on public.chats
  for insert to authenticated with check ((select auth.uid()) = user_id);
create policy "Users delete their own chats" on public.chats
  for delete to authenticated using ((select auth.uid()) = user_id);
