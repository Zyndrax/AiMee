-- Private, device-scoped core storage. Plaintext device credentials never enter SQL.
create table public.aimee_core_devices (
  token_hash text primary key check (token_hash ~ '^[0-9a-f]{64}$'),
  owner_id text not null,
  label text not null,
  created_at timestamptz not null default now(),
  revoked_at timestamptz
);
create table public.aimee_core_records (
  owner_id text not null,
  kind text not null check (kind in ('memory','workflow','message','task','settings','personality')),
  record_id text not null,
  payload jsonb not null default '{}'::jsonb,
  deleted boolean not null default false,
  updated_at timestamptz not null default clock_timestamp(),
  primary key (owner_id,kind,record_id)
);
create index aimee_core_records_updated on public.aimee_core_records(owner_id,updated_at);
alter table public.aimee_core_devices enable row level security;
alter table public.aimee_core_records enable row level security;
revoke all on public.aimee_core_devices,public.aimee_core_records from anon,authenticated;

create function public.aimee_core_pull(p_token text,p_since timestamptz default '1970-01-01')
returns setof public.aimee_core_records
language plpgsql security definer set search_path = '' as $$
declare v_owner text;
begin
  if length(p_token) < 32 or length(p_token) > 256 then raise exception 'Invalid device credential' using errcode='28000'; end if;
  select owner_id into v_owner from public.aimee_core_devices
  where token_hash=encode(extensions.digest(p_token,'sha256'),'hex') and revoked_at is null;
  if v_owner is null then raise exception 'Invalid device credential' using errcode='28000'; end if;
  return query select r.* from public.aimee_core_records r
    where r.owner_id=v_owner and r.updated_at >= p_since
    order by r.updated_at,r.kind,r.record_id limit 1000;
end; $$;

create function public.aimee_core_push(p_token text,p_operations jsonb)
returns integer language plpgsql security definer set search_path = '' as $$
declare v_owner text; op jsonb; v_count integer := 0;
begin
  if length(p_token) < 32 or length(p_token) > 256 then raise exception 'Invalid device credential' using errcode='28000'; end if;
  select owner_id into v_owner from public.aimee_core_devices
    where token_hash=encode(extensions.digest(p_token,'sha256'),'hex') and revoked_at is null;
  if v_owner is null then raise exception 'Invalid device credential' using errcode='28000'; end if;
  if jsonb_typeof(p_operations) <> 'array' or jsonb_array_length(p_operations)>200 then raise exception 'Invalid operation batch'; end if;
  for op in select value from jsonb_array_elements(p_operations) loop
    if op->>'kind' not in ('memory','workflow','message','task','settings','personality') or length(op->>'record_id') not between 1 and 256 or octet_length((op->'payload')::text)>65536 then raise exception 'Invalid core record'; end if;
    insert into public.aimee_core_records(owner_id,kind,record_id,payload,deleted,updated_at)
      values(v_owner,op->>'kind',op->>'record_id',coalesce(op->'payload','{}'::jsonb),coalesce((op->>'deleted')::boolean,false),clock_timestamp())
      on conflict(owner_id,kind,record_id) do update
      set payload=excluded.payload,deleted=excluded.deleted,updated_at=excluded.updated_at;
    v_count:=v_count+1;
  end loop;
  return v_count;
end; $$;
revoke all on function public.aimee_core_pull(text,timestamptz) from public;
revoke all on function public.aimee_core_push(text,jsonb) from public;
grant execute on function public.aimee_core_pull(text,timestamptz) to anon,authenticated;
grant execute on function public.aimee_core_push(text,jsonb) to anon,authenticated;
