import asyncio
import logging
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Optional

import discord
from aiohttp import web
from discord.ext import commands, tasks
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("discord_vc_sitter")

REJOIN_DELAY_SECONDS = 8
MOVE_BACK_DELAY_SECONDS = 3
JOIN_SOUND_DELAY_SECONDS = 1.5


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as 'Xh Ym Zs'."""
    total_secs = max(0, int(seconds))
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h {minutes}m {secs}s"


def _format_sound_list(names: list[str], max_len: int = 1000) -> str:
    """Format sound names into a Discord embed field value within character limits."""
    if not names:
        return "*None available*"

    lines: list[str] = []
    current_len = 0
    for idx, name in enumerate(names):
        entry = f"`{name}`"
        sep = ", " if lines else ""
        addition = len(sep) + len(entry)
        remaining = len(names) - idx
        suffix = f" ... (+{remaining} more)"
        if current_len + addition + len(suffix) > max_len:
            lines.append(suffix.lstrip())
            break
        if sep:
            lines[-1] = f"{lines[-1]}{sep}{entry}"
        else:
            lines.append(entry)
        current_len += addition
    return "".join(lines)


class VCSitterBot(commands.Bot):
    """24/7 Discord VC Sitter + Soundboard-on-Join Bot with aiohttp keep-alive."""

    def __init__(
        self,
        guild_id: int,
        target_vc_id: int,
        port: int,
        soundboard_name: str,
        sound_cooldown_seconds: float,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True

        super().__init__(command_prefix="!", intents=intents)

        self.guild_id = guild_id
        self.target_vc_id = target_vc_id
        self.port = port
        self.soundboard_name = soundboard_name
        self.sound_cooldown_seconds = sound_cooldown_seconds

        self.vc_lock = asyncio.Lock()
        self.manual_leave: bool = False

        self.vc_connected_since: Optional[datetime] = None
        self.total_vc_seconds: float = 0.0
        self.last_sound_time: float = 0.0

        self._initialized: bool = False
        self._rejoin_task: Optional[asyncio.Task] = None
        self._move_back_task: Optional[asyncio.Task] = None
        self._http_runner: Optional[web.AppRunner] = None

    async def setup_hook(self) -> None:
        """Start the Render keep-alive aiohttp server and 60s watchdog loop."""
        await self._start_keepalive_server()
        if not self.watchdog.is_running():
            self.watchdog.start()

    async def _start_keepalive_server(self) -> None:
        app = web.Application()
        # Only register add_get: aiohttp registers HEAD automatically on GET routes.
        app.router.add_get("/", self._handle_health)
        app.router.add_get("/health", self._handle_health)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.port)
        await site.start()
        self._http_runner = runner
        logger.info("Keep-alive HTTP server listening on 0.0.0.0:%d", self.port)

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.Response(text="OK", status=200)

    async def close(self) -> None:
        """Gracefully cancel tasks, disconnect voice client, and stop HTTP server."""
        if self.watchdog.is_running():
            self.watchdog.cancel()

        for task in (self._rejoin_task, self._move_back_task):
            if task and not task.done():
                task.cancel()

        async with self.vc_lock:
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

    async def _update_presence(self) -> None:
        """Update the bot's visible Discord status with current VC session time."""
        current_session, _ = self.get_vc_times()
        if self.manual_leave:
            status_text = "VC | Paused (!join)"
        elif current_session is not None:
            status_text = f"VC | {format_duration(current_session)}"
        else:
            status_text = "VC | Reconnecting..."

        try:
            await self.change_presence(
                activity=discord.Activity(
                    type=discord.ActivityType.listening,
                    name=status_text,
                )
            )
        except Exception as exc:
            logger.debug("Could not update presence: %s", exc)

    async def _get_target_channel(self) -> discord.VoiceChannel | discord.StageChannel:
        guild = self.get_guild(self.guild_id)
        if guild is None:
            raise RuntimeError(
                f"Guild {self.guild_id} not found. Verify GUILD_ID and bot membership."
            )

        channel = guild.get_channel(self.target_vc_id)
        if channel is None:
            channel = await guild.fetch_channel(self.target_vc_id)

        if not isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
            raise RuntimeError(
                f"Channel {self.target_vc_id} is not a voice or stage channel."
            )
        return channel

    async def _ensure_connected_locked(self) -> Optional[discord.VoiceClient]:
        """Ensure the bot is connected to TARGET_VC_ID unmuted & undeafened. Hold vc_lock."""
        if self.manual_leave:
            return None

        channel = await self._get_target_channel()
        guild = channel.guild
        vc = guild.voice_client

        if vc and vc.is_connected():
            if vc.channel and vc.channel.id != channel.id:
                await vc.move_to(channel)
                logger.info("Moved back to target VC '%s' (%d)", channel.name, channel.id)
            self._mark_vc_connected()
            return vc

        if vc is not None:
            try:
                await vc.disconnect(force=True)
            except Exception:
                pass

        vc = await channel.connect(
            reconnect=True,
            timeout=20.0,
            self_deaf=False,
            self_mute=False,
        )
        self._mark_vc_connected()
        logger.info("Connected to voice channel '%s' (%d)", channel.name, channel.id)
        return vc

    async def _delayed_rejoin(self) -> None:
        """Wait 8 seconds after an unexpected disconnect, then rejoin TARGET_VC_ID."""
        try:
            await asyncio.sleep(REJOIN_DELAY_SECONDS)
            if self.manual_leave:
                return
            async with self.vc_lock:
                if self.manual_leave:
                    return
                guild = self.get_guild(self.guild_id)
                vc = guild.voice_client if guild else None
                if vc is None or not vc.is_connected():
                    logger.info("Auto-rejoining TARGET_VC_ID after disconnect...")
                    await self._ensure_connected_locked()
            await self._update_presence()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Auto-rejoin failed: %s", exc)

    async def _delayed_move_back(self) -> None:
        """Wait 3 seconds after being dragged to another VC, then return to TARGET_VC_ID."""
        try:
            await asyncio.sleep(MOVE_BACK_DELAY_SECONDS)
            if self.manual_leave:
                return
            async with self.vc_lock:
                if self.manual_leave:
                    return
                guild = self.get_guild(self.guild_id)
                vc = guild.voice_client if guild else None
                if vc and vc.is_connected() and vc.channel and vc.channel.id != self.target_vc_id:
                    logger.info("Dragged out of TARGET_VC_ID; moving back...")
                    await self._ensure_connected_locked()
                elif vc is None or not vc.is_connected():
                    await self._ensure_connected_locked()
            await self._update_presence()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Move-back to TARGET_VC_ID failed: %s", exc)

    async def _select_sound(self, guild: discord.Guild):
        """Select a soundboard clip from server sounds with default sounds fallback."""
        guild_sounds = [
            s for s in await guild.fetch_soundboard_sounds() if getattr(s, "available", True)
        ]

        if self.soundboard_name:
            target_lower = self.soundboard_name.lower()
            match = next((s for s in guild_sounds if s.name.lower() == target_lower), None)
            if match is not None:
                return match

            default_sounds = await self.fetch_soundboard_default_sounds()
            match = next((s for s in default_sounds if s.name.lower() == target_lower), None)
            if match is not None:
                return match

            logger.warning(
                "Configured SOUNDBOARD_NAME '%s' was not found; falling back to random sound.",
                self.soundboard_name,
            )
            pool = guild_sounds if guild_sounds else default_sounds
            return random.choice(pool) if pool else None

        pool = guild_sounds if guild_sounds else await self.fetch_soundboard_default_sounds()
        return random.choice(pool) if pool else None

    async def _play_join_sound(self, channel: discord.VoiceChannel | discord.StageChannel) -> None:
        """Wait 1.5s for the member's audio stream, then play a soundboard clip."""
        try:
            await asyncio.sleep(JOIN_SOUND_DELAY_SECONDS)
            if self.manual_leave:
                return

            vc = channel.guild.voice_client
            if not vc or not vc.is_connected() or not vc.channel or vc.channel.id != self.target_vc_id:
                return

            sound = await self._select_sound(channel.guild)
            if sound is None:
                logger.warning("No soundboard sounds available to play.")
                return

            await channel.send_sound(sound)
            logger.info("Played soundboard clip '%s' in #%s", sound.name, channel.name)
        except discord.Forbidden:
            logger.warning(
                "Missing 'Use Soundboard' permission (or bot is server-muted/deafened) in #%s (%d).",
                channel.name,
                channel.id,
            )
        except discord.HTTPException as exc:
            logger.warning("Discord API error while playing soundboard clip: %s", exc)
        except Exception as exc:
            logger.exception("Unexpected error playing join sound: %s", exc)

    async def on_ready(self) -> None:
        logger.info("Logged in as %s (ID: %s)", self.user, self.user.id if self.user else "?")
        if self._initialized:
            return
        self._initialized = True

        async with self.vc_lock:
            if not self.manual_leave:
                try:
                    await self._ensure_connected_locked()
                except Exception as exc:
                    logger.exception("Startup auto-join failed: %s", exc)
        await self._update_presence()

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        if self.user is None:
            return

        # 1. Handle the bot's own voice state changes
        if member.id == self.user.id:
            if before.channel is None and after.channel is not None:
                self._mark_vc_connected()
                await self._update_presence()
            elif before.channel is not None and after.channel is None:
                self._mark_vc_disconnected()
                await self._update_presence()
                if not self.manual_leave:
                    logger.warning(
                        "Disconnected from VC. Waiting %ds before auto-rejoin...",
                        REJOIN_DELAY_SECONDS,
                    )
                    if self._rejoin_task and not self._rejoin_task.done():
                        self._rejoin_task.cancel()
                    self._rejoin_task = asyncio.create_task(self._delayed_rejoin())
            elif (
                before.channel is not None
                and after.channel is not None
                and after.channel.id != self.target_vc_id
                and not self.manual_leave
            ):
                logger.info(
                    "Moved to '%s' (%d). Waiting %ds before returning to TARGET_VC_ID...",
                    after.channel.name,
                    after.channel.id,
                    MOVE_BACK_DELAY_SECONDS,
                )
                if self._move_back_task and not self._move_back_task.done():
                    self._move_back_task.cancel()
                self._move_back_task = asyncio.create_task(self._delayed_move_back())
            return

        # 2. Trigger Soundboard-on-Join when a human member freshly enters TARGET_VC_ID
        if member.bot:
            return
        if after.channel is None or after.channel.id != self.target_vc_id:
            return
        if before.channel == after.channel:
            return
        if self.manual_leave:
            return

        vc = member.guild.voice_client
        if not vc or not vc.is_connected() or not vc.channel or vc.channel.id != self.target_vc_id:
            return

        now = time.monotonic()
        if now - self.last_sound_time < self.sound_cooldown_seconds:
            return
        self.last_sound_time = now

        asyncio.create_task(self._play_join_sound(after.channel))

    @tasks.loop(seconds=60)
    async def watchdog(self) -> None:
        """Verify bot stays in TARGET_VC_ID and refresh Discord status every 60s."""
        if not self.manual_leave and not self.vc_lock.locked():
            guild = self.get_guild(self.guild_id)
            if guild is not None:
                vc = guild.voice_client
                in_target = (
                    vc is not None
                    and vc.is_connected()
                    and vc.channel is not None
                    and vc.channel.id == self.target_vc_id
                )
                if not in_target:
                    self._mark_vc_disconnected()
                    logger.warning("Watchdog detected bot not in TARGET_VC_ID. Reconnecting...")
                    async with self.vc_lock:
                        if not self.manual_leave:
                            try:
                                await self._ensure_connected_locked()
                            except Exception as exc:
                                logger.error("Watchdog VC recovery failed: %s", exc)
                else:
                    self._mark_vc_connected()

        await self._update_presence()

    @watchdog.before_loop
    async def before_watchdog(self) -> None:
        await self.wait_until_ready()


def register_commands(bot: VCSitterBot) -> None:
    """Register prefix commands on the VCSitterBot instance."""

    @bot.command(name="join")
    async def join_cmd(ctx: commands.Context) -> None:
        """Reset manual_leave, join TARGET_VC_ID, and confirm in chat."""
        for task in (bot._rejoin_task, bot._move_back_task):
            if task and not task.done():
                task.cancel()

        async with bot.vc_lock:
            bot.manual_leave = False
            try:
                vc = await bot._ensure_connected_locked()
            except Exception as exc:
                await ctx.send(f"Failed to join target voice channel: {exc}")
                return

        await bot._update_presence()
        if vc and vc.channel:
            await ctx.send(
                f"Joined `{vc.channel.name}` (`{vc.channel.id}`). Auto-rejoin enabled."
            )
        else:
            await ctx.send("Failed to connect to the target voice channel.")

    @bot.command(name="leave")
    @commands.has_permissions(administrator=True)
    async def leave_cmd(ctx: commands.Context) -> None:
        """(Admin Only) Disconnect from VC and pause auto-rejoin until !join."""
        bot.manual_leave = True
        for task in (bot._rejoin_task, bot._move_back_task):
            if task and not task.done():
                task.cancel()

        async with bot.vc_lock:
            guild = bot.get_guild(bot.guild_id)
            vc = guild.voice_client if guild else None
            if vc:
                await vc.disconnect(force=True)
            bot._mark_vc_disconnected()

        await bot._update_presence()
        await ctx.send("Left the voice channel. Auto-rejoin paused until `!join` is used.")

    @leave_cmd.error
    async def leave_error(ctx: commands.Context, error: commands.CommandError) -> None:
        if isinstance(error, commands.MissingPermissions):
            await ctx.send("Administrator permission is required to use `!leave`.")
        else:
            await ctx.send(f"Error executing `!leave`: {error}")

    @bot.command(name="status")
    async def status_cmd(ctx: commands.Context) -> None:
        """Display VC connection state, session time, total time, and auto-rejoin status."""
        current_session, total_vc = bot.get_vc_times()
        session_str = (
            format_duration(current_session)
            if current_session is not None
            else "Not connected"
        )
        total_str = format_duration(total_vc)

        guild = bot.get_guild(bot.guild_id)
        vc = guild.voice_client if guild else None
        if bot.manual_leave:
            conn_state = "Disconnected (Manual Leave)"
            auto_rejoin = "Paused (until `!join`)"
        elif vc and vc.is_connected() and vc.channel:
            if vc.channel.id == bot.target_vc_id:
                conn_state = f"Connected to `{vc.channel.name}`"
            else:
                conn_state = f"Connected to `{vc.channel.name}` (moving back)"
            auto_rejoin = "Enabled"
        else:
            conn_state = "Disconnected (Reconnecting...)"
            auto_rejoin = "Enabled"

        sound_cfg = bot.soundboard_name if bot.soundboard_name else "Random"

        embed = discord.Embed(
            title="24/7 VC Sitter Status",
            color=discord.Color.blurple(),
        )
        embed.add_field(name="Connection State", value=conn_state, inline=False)
        embed.add_field(name="Current VC Session", value=session_str, inline=True)
        embed.add_field(name="Total VC Time (Startup)", value=total_str, inline=True)
        embed.add_field(name="Auto-Rejoin", value=auto_rejoin, inline=True)
        embed.add_field(
            name="Join Sound",
            value=f"`{sound_cfg}` (Cooldown: {int(bot.sound_cooldown_seconds)}s)",
            inline=False,
        )
        await ctx.send(embed=embed)

    @bot.command(name="sounds")
    async def sounds_cmd(ctx: commands.Context) -> None:
        """List available Server and Discord Default soundboard names."""
        guild = ctx.guild or bot.get_guild(bot.guild_id)
        server_names: list[str] = []
        default_names: list[str] = []

        try:
            if guild is not None:
                guild_sounds = await guild.fetch_soundboard_sounds()
                server_names = [
                    s.name for s in guild_sounds if getattr(s, "available", True)
                ]
            default_sounds = await bot.fetch_soundboard_default_sounds()
            default_names = [s.name for s in default_sounds]
        except Exception as exc:
            await ctx.send(f"Failed to fetch soundboard sounds: {exc}")
            return

        embed = discord.Embed(
            title="Available Soundboard Sounds",
            description="Set `SOUNDBOARD_NAME` to one of these names, or leave blank for random.",
            color=discord.Color.green(),
        )
        embed.add_field(
            name=f"Server Soundboard ({len(server_names)})",
            value=_format_sound_list(server_names),
            inline=False,
        )
        embed.add_field(
            name=f"Discord Default Soundboard ({len(default_names)})",
            value=_format_sound_list(default_names),
            inline=False,
        )
        await ctx.send(embed=embed)


def load_config() -> tuple[str, int, int, int, str, float]:
    """Read and validate environment variables."""
    token = os.getenv("DISCORD_TOKEN", "").strip()
    guild_id_raw = os.getenv("GUILD_ID", "").strip()
    vc_id_raw = os.getenv("TARGET_VC_ID", "").strip()
    port_raw = os.getenv("PORT", "10000").strip()
    soundboard_name = os.getenv("SOUNDBOARD_NAME", "").strip()
    cooldown_raw = os.getenv("SOUND_COOLDOWN_SECONDS", "10").strip()

    missing = [
        name
        for name, val in [
            ("DISCORD_TOKEN", token),
            ("GUILD_ID", guild_id_raw),
            ("TARGET_VC_ID", vc_id_raw),
        ]
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    try:
        guild_id = int(guild_id_raw)
        target_vc_id = int(vc_id_raw)
        port = int(port_raw)
        cooldown = max(0.0, float(cooldown_raw))
    except ValueError as exc:
        raise ValueError(
            "GUILD_ID, TARGET_VC_ID, PORT must be integers and SOUND_COOLDOWN_SECONDS must be a number."
        ) from exc

    return token, guild_id, target_vc_id, port, soundboard_name, cooldown


def main() -> None:
    try:
        token, guild_id, target_vc_id, port, soundboard_name, cooldown = load_config()
    except ValueError as exc:
        logger.critical("Configuration error: %s", exc)
        sys.exit(1)

    bot = VCSitterBot(
        guild_id=guild_id,
        target_vc_id=target_vc_id,
        port=port,
        soundboard_name=soundboard_name,
        sound_cooldown_seconds=cooldown,
    )
    register_commands(bot)
    bot.run(token, log_handler=None)


if __name__ == "__main__":
    main()
