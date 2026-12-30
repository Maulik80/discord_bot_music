import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Optional

import discord
import yt_dlp
from aiohttp import web
from discord.ext import commands, tasks
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("discord_music_bot")

FFMPEG_BEFORE_OPTIONS = "-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5"
FFMPEG_OPTIONS = "-vn"
DEFAULT_VOLUME = 0.15
REJOIN_DELAY_SECONDS = 5
MAX_CONSECUTIVE_TRACK_FAILURES = 5


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a human-readable duration string."""
    total_secs = max(0, int(seconds))
    days, rem = divmod(total_secs, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def _build_ytdl_options(extract_flat: bool) -> dict:
    """Build yt-dlp options, automatically attaching cookies.txt if present."""
    opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
        "default_search": "auto",
    }
    if extract_flat:
        opts["extract_flat"] = "in_playlist"
        opts["ignoreerrors"] = True
    else:
        opts["format"] = "bestaudio/best"
        opts["noplaylist"] = True
        opts["ignoreerrors"] = False

    if os.path.isfile("cookies.txt"):
        opts["cookiefile"] = "cookies.txt"

    return opts


def _extract_playlist_sync(url: str) -> list[dict[str, str]]:
    """Extract track metadata (URL + title) for a YouTube video or playlist."""
    opts = _build_ytdl_options(extract_flat=True)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise ValueError("Could not extract any information from the provided link.")

    tracks: list[dict[str, str]] = []
    entries = info.get("entries")
    if entries is not None:
        for entry in entries:
            if not entry:
                continue
            track_url = entry.get("webpage_url") or entry.get("url")
            if track_url and not str(track_url).startswith("http"):
                track_url = f"https://www.youtube.com/watch?v={track_url}"
            elif not track_url and entry.get("id"):
                track_url = f"https://www.youtube.com/watch?v={entry['id']}"

            if not track_url:
                continue

            tracks.append(
                {
                    "url": track_url,
                    "title": entry.get("title") or "Unknown Track",
                }
            )
    else:
        track_url = info.get("webpage_url") or url
        tracks.append(
            {
                "url": track_url,
                "title": info.get("title") or "Unknown Track",
            }
        )

    if not tracks:
        raise ValueError("No playable tracks were found in the provided link.")

    return tracks


def _resolve_stream_sync(webpage_url: str) -> tuple[str, str]:
    """Resolve a fresh direct audio stream URL for a single track via yt-dlp."""
    opts = _build_ytdl_options(extract_flat=False)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(webpage_url, download=False)

    if not info:
        raise ValueError(f"Failed to resolve audio stream for {webpage_url}")

    if "entries" in info and info["entries"]:
        valid_entries = [entry for entry in info["entries"] if entry]
        if not valid_entries:
            raise ValueError(f"No playable entry found for {webpage_url}")
        info = valid_entries[0]

    stream_url = info.get("url")
    if not stream_url:
        raise ValueError(f"No direct stream URL returned for {webpage_url}")

    title = info.get("title") or webpage_url
    return stream_url, title


class MusicBot(commands.Bot):
    """24/7 Discord Voice Channel Music Bot with keep-alive HTTP server and watchdog."""

    def __init__(
        self,
        guild_id: int,
        target_vc_id: int,
        default_playlist_url: str,
        port: int,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True

        super().__init__(command_prefix="!", intents=intents)

        self.guild_id = guild_id
        self.target_vc_id = target_vc_id
        self.default_playlist_url = default_playlist_url
        self.port = port

        self.playlist: list[dict[str, str]] = []
        self.current_index: int = 0
        self.current_title: str = "None"
        self.volume: float = DEFAULT_VOLUME

        self.manual_leave: bool = False
        self.is_paused: bool = False

        self.vc_connected_since: Optional[datetime] = None
        self.total_vc_seconds: float = 0.0

        self._play_lock = asyncio.Lock()
        self._play_generation: int = 0
        self._is_resolving: bool = False
        self._initialized: bool = False
        self._rejoin_task: Optional[asyncio.Task] = None
        self._http_runner: Optional[web.AppRunner] = None

    async def setup_hook(self) -> None:
        """Start the Render keep-alive aiohttp server and background watchdog."""
        await self._start_keepalive_server()
        if not self.watchdog.is_running():
            self.watchdog.start()

    async def _start_keepalive_server(self) -> None:
        app = web.Application()
        app.router.add_route("GET", "/", self._handle_health)
        app.router.add_route("HEAD", "/", self._handle_health)
        app.router.add_route("GET", "/health", self._handle_health)
        app.router.add_route("HEAD", "/health", self._handle_health)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.port)
        await site.start()
        self._http_runner = runner
        logger.info("Keep-alive HTTP server listening on 0.0.0.0:%d", self.port)

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.Response(text="OK", status=200)

    async def close(self) -> None:
        """Cleanly shut down background tasks, voice connection, and HTTP server."""
        if self.watchdog.is_running():
            self.watchdog.cancel()

        if self._rejoin_task and not self._rejoin_task.done():
            self._rejoin_task.cancel()

        guild = self.get_guild(self.guild_id)
        if guild and guild.voice_client:
            try:
                await guild.voice_client.disconnect(force=True)
            except Exception as exc:
                logger.warning("Error disconnecting voice client on close: %s", exc)
            self._mark_vc_disconnected()

        if self._http_runner:
            await self._http_runner.cleanup()
            self._http_runner = None

        await super().close()

    def _mark_vc_connected(self) -> None:
        if self.vc_connected_since is None:
            self.vc_connected_since = datetime.now(timezone.utc)

    def _mark_vc_disconnected(self) -> None:
        if self.vc_connected_since is not None:
            elapsed = (datetime.now(timezone.utc) - self.vc_connected_since).total_seconds()
            self.total_vc_seconds += max(0.0, elapsed)
            self.vc_connected_since = None

    def get_vc_times(self) -> tuple[Optional[float], float]:
        """Return (current_session_seconds, total_vc_seconds_since_startup)."""
        if self.vc_connected_since is None:
            return None, self.total_vc_seconds
        current = max(0.0, (datetime.now(timezone.utc) - self.vc_connected_since).total_seconds())
        return current, self.total_vc_seconds + current

    async def _get_target_channel(self) -> discord.abc.Connectable:
        guild = self.get_guild(self.guild_id)
        if guild is None:
            raise RuntimeError(f"Guild {self.guild_id} not found. Verify GUILD_ID and bot membership.")

        channel = guild.get_channel(self.target_vc_id)
        if channel is None:
            channel = await guild.fetch_channel(self.target_vc_id)

        if not isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
            raise RuntimeError(f"Channel {self.target_vc_id} is not a voice or stage channel.")

        return channel

    async def _connect_vc_locked(self) -> discord.VoiceClient:
        """Connect to or move to TARGET_VC_ID. Must be called under _play_lock."""
        channel = await self._get_target_channel()
        guild = channel.guild
        vc = guild.voice_client

        if vc and vc.is_connected():
            if vc.channel.id != channel.id:
                await vc.move_to(channel)
            self._mark_vc_connected()
            return vc

        if vc is not None:
            try:
                await vc.disconnect(force=True)
            except Exception:
                pass

        vc = await channel.connect(reconnect=True, timeout=20.0)
        self._mark_vc_connected()
        logger.info("Connected to voice channel '%s' (%d)", channel.name, channel.id)
        return vc

    async def _ensure_default_playlist_locked(self) -> None:
        if not self.playlist:
            logger.info("Loading default playlist: %s", self.default_playlist_url)
            self.playlist = await asyncio.to_thread(
                _extract_playlist_sync, self.default_playlist_url
            )
            self.current_index = 0
            logger.info("Loaded %d track(s) into playlist.", len(self.playlist))

    async def _play_current_locked(self) -> None:
        """Resolve and start playing the current track. Must be called under _play_lock."""
        if self.manual_leave:
            return

        vc = await self._connect_vc_locked()
        await self._ensure_default_playlist_locked()

        if not self.playlist:
            return

        max_attempts = min(len(self.playlist), MAX_CONSECUTIVE_TRACK_FAILURES)
        self._is_resolving = True
        try:
            for _ in range(max_attempts):
                if self.manual_leave or not vc.is_connected():
                    return

                self.current_index %= len(self.playlist)
                track = self.playlist[self.current_index]

                try:
                    stream_url, resolved_title = await asyncio.to_thread(
                        _resolve_stream_sync, track["url"]
                    )
                    track["title"] = resolved_title
                    self.current_title = resolved_title

                    ffmpeg_source = discord.FFmpegPCMAudio(
                        stream_url,
                        before_options=FFMPEG_BEFORE_OPTIONS,
                        options=FFMPEG_OPTIONS,
                    )
                    audio_source = discord.PCMVolumeTransformer(
                        ffmpeg_source, volume=self.volume
                    )

                    self._play_generation += 1
                    gen = self._play_generation
                    self.is_paused = False

                    if vc.is_playing() or vc.is_paused():
                        vc.stop()

                    def after_playback(error: Optional[Exception], playback_gen: int = gen) -> None:
                        self.loop.call_soon_threadsafe(
                            self._schedule_track_end, playback_gen, error
                        )

                    vc.play(audio_source, after=after_playback)
                    logger.info(
                        "Now playing [%d/%d]: %s",
                        self.current_index + 1,
                        len(self.playlist),
                        self.current_title,
                    )
                    return
                except Exception as exc:
                    logger.error(
                        "Failed to play track '%s' (%s): %s",
                        track["title"],
                        track["url"],
                        exc,
                    )
                    self.current_index = (self.current_index + 1) % len(self.playlist)
        finally:
            self._is_resolving = False

        logger.error("Exceeded max consecutive track failures; watchdog will retry.")

    def _schedule_track_end(
        self, playback_gen: int, error: Optional[Exception]
    ) -> None:
        asyncio.create_task(self._on_track_end(playback_gen, error))

    async def _on_track_end(self, playback_gen: int, error: Optional[Exception]) -> None:
        if error:
            logger.error("Audio player error: %s", error)

        if playback_gen != self._play_generation or self.manual_leave:
            return

        async with self._play_lock:
            if playback_gen != self._play_generation or self.manual_leave or self.is_paused:
                return
            if self.playlist:
                self.current_index = (self.current_index + 1) % len(self.playlist)
            try:
                await self._play_current_locked()
            except Exception as exc:
                logger.exception("Error advancing to next track: %s", exc)

    async def _delayed_rejoin(self) -> None:
        """Rejoin TARGET_VC_ID within 10 seconds after an unexpected disconnect."""
        try:
            await asyncio.sleep(REJOIN_DELAY_SECONDS)
            if self.manual_leave:
                return
            async with self._play_lock:
                if self.manual_leave:
                    return
                guild = self.get_guild(self.guild_id)
                vc = guild.voice_client if guild else None
                if vc is None or not vc.is_connected():
                    logger.info("Auto-rejoining voice channel after disconnect...")
                    await self._play_current_locked()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Auto-rejoin attempt failed: %s", exc)

    async def on_ready(self) -> None:
        logger.info("Logged in as %s (ID: %s)", self.user, self.user.id if self.user else "?")
        if self._initialized:
            return
        self._initialized = True

        async with self._play_lock:
            if not self.manual_leave:
                try:
                    await self._play_current_locked()
                except Exception as exc:
                    logger.exception("Startup auto-join/play failed: %s", exc)

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        if self.user is None or member.id != self.user.id:
            return

        if before.channel is None and after.channel is not None:
            self._mark_vc_connected()
        elif before.channel is not None and after.channel is None:
            self._mark_vc_disconnected()
            if not self.manual_leave:
                logger.warning("Disconnected from voice channel. Scheduling auto-rejoin...")
                if self._rejoin_task and not self._rejoin_task.done():
                    self._rejoin_task.cancel()
                self._rejoin_task = asyncio.create_task(self._delayed_rejoin())

    @tasks.loop(seconds=10)
    async def watchdog(self) -> None:
        """Verify VC connection and restart playback if stream stalls silently."""
        if self.manual_leave or self._play_lock.locked() or self._is_resolving:
            return

        guild = self.get_guild(self.guild_id)
        if guild is None:
            return

        vc = guild.voice_client
        if vc is None or not vc.is_connected():
            self._mark_vc_disconnected()
            logger.warning("Watchdog detected disconnected VC. Rejoining...")
            async with self._play_lock:
                if not self.manual_leave:
                    try:
                        await self._play_current_locked()
                    except Exception as exc:
                        logger.error("Watchdog rejoin failed: %s", exc)
            return

        self._mark_vc_connected()

        if self.is_paused and vc.is_paused():
            return

        if not self.is_paused and not vc.is_playing() and not vc.is_paused():
            logger.warning("Watchdog detected stalled/idle playback. Restarting...")
            async with self._play_lock:
                if not self.manual_leave and not self.is_paused:
                    vc = guild.voice_client
                    if vc and vc.is_connected() and not vc.is_playing() and not vc.is_paused():
                        try:
                            await self._play_current_locked()
                        except Exception as exc:
                            logger.error("Watchdog playback restart failed: %s", exc)

    @watchdog.before_loop
    async def before_watchdog(self) -> None:
        await self.wait_until_ready()


def register_commands(bot: MusicBot) -> None:
    """Register prefix commands on the MusicBot instance."""

    @bot.command(name="join")
    async def join_cmd(ctx: commands.Context) -> None:
        """Reset manual leave flag, join TARGET_VC_ID, and start/resume playback."""
        async with bot._play_lock:
            bot.manual_leave = False
            vc = await bot._connect_vc_locked()

            if bot.is_paused and vc.is_paused():
                bot.is_paused = False
                vc.resume()
                await ctx.send(f"Joined `{vc.channel.name}` and resumed playback.")
                return

            if not vc.is_playing():
                bot.is_paused = False
                await bot._play_current_locked()
                await ctx.send(
                    f"Joined `{vc.channel.name}` and started playing **{bot.current_title}**."
                )
            else:
                await ctx.send(f"Already connected to `{vc.channel.name}` and playing.")

    @bot.command(name="leave")
    @commands.has_permissions(administrator=True)
    async def leave_cmd(ctx: commands.Context) -> None:
        """(Admin Only) Stop music, disconnect from VC, and pause auto-rejoin."""
        bot.manual_leave = True
        bot.is_paused = False
        bot._play_generation += 1

        if bot._rejoin_task and not bot._rejoin_task.done():
            bot._rejoin_task.cancel()

        async with bot._play_lock:
            guild = bot.get_guild(bot.guild_id)
            vc = guild.voice_client if guild else None
            if vc:
                if vc.is_playing() or vc.is_paused():
                    vc.stop()
                await vc.disconnect(force=True)
            bot._mark_vc_disconnected()

        await ctx.send("Left the voice channel. Auto-rejoin paused until `!join` is used.")

    @leave_cmd.error
    async def leave_error(ctx: commands.Context, error: commands.CommandError) -> None:
        if isinstance(error, commands.MissingPermissions):
            await ctx.send("Administrator permission is required to use `!leave`.")
        else:
            await ctx.send(f"Error executing `!leave`: {error}")

    @bot.command(name="play")
    async def play_cmd(ctx: commands.Context, *, link: str) -> None:
        """Load a YouTube song or playlist link in loop mode and play immediately."""
        async with ctx.typing():
            try:
                tracks = await asyncio.to_thread(_extract_playlist_sync, link.strip())
            except Exception as exc:
                await ctx.send(f"Failed to load link: {exc}")
                return

            async with bot._play_lock:
                bot.manual_leave = False
                bot.is_paused = False
                bot._play_generation += 1

                guild = bot.get_guild(bot.guild_id)
                vc = guild.voice_client if guild else None
                if vc and (vc.is_playing() or vc.is_paused()):
                    vc.stop()

                bot.playlist = tracks
                bot.current_index = 0
                await bot._play_current_locked()

        if len(tracks) == 1:
            await ctx.send(f"Now playing in loop mode: **{bot.current_title}**")
        else:
            await ctx.send(
                f"Loaded playlist with **{len(tracks)}** tracks in 24/7 loop mode. "
                f"Now playing: **{bot.current_title}**"
            )

    @play_cmd.error
    async def play_error(ctx: commands.Context, error: commands.CommandError) -> None:
        if isinstance(error, commands.MissingRequiredArgument):
            await ctx.send("Usage: `!play <YouTube song or playlist link>`")
        else:
            await ctx.send(f"Error executing `!play`: {error}")

    @bot.command(name="pause")
    async def pause_cmd(ctx: commands.Context) -> None:
        """Pause current playback (watchdog respects paused state)."""
        guild = bot.get_guild(bot.guild_id)
        vc = guild.voice_client if guild else None
        if not vc or not vc.is_connected():
            await ctx.send("Not currently connected to a voice channel.")
            return

        if vc.is_playing():
            bot.is_paused = True
            vc.pause()
            await ctx.send("Playback paused.")
        elif vc.is_paused():
            bot.is_paused = True
            await ctx.send("Playback is already paused.")
        else:
            await ctx.send("Nothing is currently playing.")

    @bot.command(name="resume")
    async def resume_cmd(ctx: commands.Context) -> None:
        """Resume paused playback."""
        guild = bot.get_guild(bot.guild_id)
        vc = guild.voice_client if guild else None
        if not vc or not vc.is_connected():
            await ctx.send("Not currently connected to a voice channel.")
            return

        if vc.is_paused():
            bot.is_paused = False
            vc.resume()
            await ctx.send("Playback resumed.")
        elif vc.is_playing():
            bot.is_paused = False
            await ctx.send("Playback is already active.")
        else:
            bot.is_paused = False
            async with bot._play_lock:
                await bot._play_current_locked()
            await ctx.send(f"Restarted playback: **{bot.current_title}**")

    @bot.command(name="volume")
    async def volume_cmd(ctx: commands.Context, level: int) -> None:
        """Set playback volume (1-100) for current and subsequent tracks."""
        if not 1 <= level <= 100:
            await ctx.send("Volume must be between 1 and 100.")
            return

        bot.volume = level / 100.0
        guild = bot.get_guild(bot.guild_id)
        vc = guild.voice_client if guild else None
        if vc and vc.source and isinstance(vc.source, discord.PCMVolumeTransformer):
            vc.source.volume = bot.volume

        await ctx.send(f"Volume set to **{level}%**.")

    @volume_cmd.error
    async def volume_error(ctx: commands.Context, error: commands.CommandError) -> None:
        if isinstance(error, (commands.MissingRequiredArgument, commands.BadArgument)):
            await ctx.send("Usage: `!volume <1-100>`")
        else:
            await ctx.send(f"Error executing `!volume`: {error}")

    @bot.command(name="status")
    async def status_cmd(ctx: commands.Context) -> None:
        """Display VC session time, total VC time, current track, and volume."""
        current_session, total_vc = bot.get_vc_times()
        session_str = format_duration(current_session) if current_session is not None else "Not connected"
        total_str = format_duration(total_vc)
        volume_pct = int(round(bot.volume * 100))

        guild = bot.get_guild(bot.guild_id)
        vc = guild.voice_client if guild else None
        if bot.manual_leave:
            state_str = "Disconnected (Manual Leave)"
        elif vc and vc.is_connected():
            if bot.is_paused or vc.is_paused():
                state_str = "Paused"
            elif vc.is_playing():
                state_str = "Playing"
            else:
                state_str = "Idle / Reconnecting"
        else:
            state_str = "Reconnecting"

        track_info = bot.current_title
        if len(bot.playlist) > 1 and bot.current_title != "None":
            track_info = f"{bot.current_title} (`{bot.current_index + 1}/{len(bot.playlist)}`)"

        embed = discord.Embed(title="24/7 Music Bot Status", color=discord.Color.blurple())
        embed.add_field(name="State", value=state_str, inline=True)
        embed.add_field(name="Volume", value=f"{volume_pct}%", inline=True)
        embed.add_field(name="Current Track", value=track_info, inline=False)
        embed.add_field(name="Current VC Session", value=session_str, inline=True)
        embed.add_field(name="Total VC Time (Since Startup)", value=total_str, inline=True)
        await ctx.send(embed=embed)


def load_config() -> tuple[str, int, int, str, int]:
    """Read and validate required environment variables."""
    token = os.getenv("DISCORD_TOKEN", "").strip()
    guild_id_raw = os.getenv("GUILD_ID", "").strip()
    vc_id_raw = os.getenv("TARGET_VC_ID", "").strip()
    playlist_url = (
        os.getenv("PLAYLIST_URL", "").strip()
        or os.getenv("DEFAULT_PLAYLIST_URL", "").strip()
    )
    port_raw = os.getenv("PORT", "10000").strip()

    missing = [
        name
        for name, val in [
            ("DISCORD_TOKEN", token),
            ("GUILD_ID", guild_id_raw),
            ("TARGET_VC_ID", vc_id_raw),
            ("PLAYLIST_URL", playlist_url),
        ]
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    try:
        guild_id = int(guild_id_raw)
        target_vc_id = int(vc_id_raw)
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError("GUILD_ID, TARGET_VC_ID, and PORT must be valid integers.") from exc

    return token, guild_id, target_vc_id, playlist_url, port


def main() -> None:
    try:
        token, guild_id, target_vc_id, playlist_url, port = load_config()
    except ValueError as exc:
        logger.critical("Configuration error: %s", exc)
        sys.exit(1)

    bot = MusicBot(
        guild_id=guild_id,
        target_vc_id=target_vc_id,
        default_playlist_url=playlist_url,
        port=port,
    )
    register_commands(bot)
    bot.run(token, log_handler=None)


if __name__ == "__main__":
    main()
