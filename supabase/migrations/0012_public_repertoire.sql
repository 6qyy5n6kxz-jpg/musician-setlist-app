-- Public repertoire: the song library (title, artist, instrument, year and the signature shows each
-- song is in), so the band websites can rebuild their song lists from the app. Same token as the
-- request page, which is already public on the QR code. Nothing private is returned.
create or replace function public.public_repertoire(p_token text)
returns jsonb
language sql
stable
security definer
set search_path = ''
as $$
  select coalesce(jsonb_agg(jsonb_build_object(
      'title', s.title,
      'artist', s.artist,
      'instrument', s.instrument,
      'year', s.year,
      'shows', coalesce((
        select jsonb_agg(distinct sl.name order by sl.name)
        from public.setlist_items i
        join public.setlists sl on sl.id = i.setlist_id
        where i.song_id = s.id and i.deleted_at is null and sl.deleted_at is null and sl.signature
      ), '[]'::jsonb)
    ) order by lower(s.title)), '[]'::jsonb)
  from public.profiles p
  join public.songs s on s.owner_id = p.id and s.deleted_at is null
  where p.request_token = p_token;
$$;

grant execute on function public.public_repertoire(text) to anon, authenticated;
