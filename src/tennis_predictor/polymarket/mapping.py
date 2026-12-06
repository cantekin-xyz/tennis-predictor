"""Map Polymarket player names to TML player IDs.

Names are normalised (accents, punctuation, case) and looked up first among players who
played within ACTIVE_WINDOW_DAYS before the match, then among everyone. Several match
rules are tried from strictest to loosest; a rule only counts if it finds exactly one
player, and any ambiguity leaves the name unmapped rather than guessing.
"""

import logging
import re

import pandas as pd

from tennis_predictor.utils import normalize_name

logger = logging.getLogger(__name__)

ACTIVE_WINDOW_DAYS = 400


def name_key(name: str) -> str:
    """Lowercase words without accents or punctuation: 'Félix Auger-Aliassime' -> 'felix auger aliassime'."""
    words = re.sub(r"[^a-z ]", " ", normalize_name(str(name)))
    return re.sub(r"\s+", " ", words).strip()


def _initial_key(key: str) -> str:
    """First name reduced to its initial: 'felix auger aliassime' -> 'f auger aliassime'."""
    first, _, rest = key.partition(" ")
    return f"{first[:1]} {rest}" if rest else key


def full_name_from_title(title: str, outcome: str) -> str:
    """Expand a surname-only outcome using the market title.

    Markets before about February 2026 name outcomes by surname ("Musetti") while the title
    has full names ("Shanghai Masters: Felix Auger-Aliassime vs Lorenzo Musetti").

    Returns:
        The full name in ``title`` that ends with ``outcome``, or ``outcome`` unchanged.
    """
    if ":" not in title or " vs " not in title:
        return outcome
    players = [p.strip() for p in title.split(":", 1)[1].split(" vs ")]
    key = name_key(outcome)
    hits = [p for p in players if name_key(p) == key or name_key(p).endswith(" " + key)]
    return hits[0] if len(hits) == 1 else outcome


class PlayerIndex:
    """Look up TML player IDs by name, preferring players active around a date."""

    def __init__(self, matches: pd.DataFrame) -> None:
        """Index every (player_id, name) pair in ``matches`` with its first and last match date."""
        sides = [matches[["match_date", f"{side}_id", f"{side}_name"]].set_axis(["date", "player_id", "name"], axis=1)
                 for side in ("winner", "loser")]
        players = pd.concat(sides, ignore_index=True).dropna(subset=["player_id", "name"])
        players["player_id"] = players["player_id"].astype(str)
        players["key"] = players["name"].map(name_key)
        players["initial_key"] = players["key"].map(_initial_key)
        self._players = (players.groupby(["player_id", "key", "initial_key"], as_index=False)["date"]
                         .agg(["min", "max"]))

    @staticmethod
    def _matches_by_rule(players: pd.DataFrame, key: str) -> list[set[str]]:
        """Player IDs matched by each rule, strictest first."""
        rules = [
            players["key"] == key,                                                  # exact
            players["key"].str.replace(" ", "", regex=False) == key.replace(" ", ""),  # 'soon woo' = 'soonwoo'
            players["initial_key"] == _initial_key(key),                            # initial + surname
        ]
        words = key.split(" ")
        if len(words) >= 2:                                                         # 'tomas barrios' in 'tomas barrios vera'
            first, last = words[0], words[-1]
            rules.append(players["key"].str.split(" ").map(lambda w: w[0] == first and last in w[1:]))
        return [set(players.loc[rule, "player_id"]) for rule in rules]

    def lookup(self, name: str, on_date: pd.Timestamp | None = None) -> str | None:
        """The unique player ID for ``name``, or None if no rule identifies exactly one player.

        Args:
            name: Player name as Polymarket writes it.
            on_date: Match date; if given, players active within ACTIVE_WINDOW_DAYS are tried first.
        """
        key = name_key(name)
        pools = [self._players]
        if on_date is not None:
            date = pd.Timestamp(on_date)
            date = date.tz_convert(None) if date.tzinfo else date
            pools.insert(0, self._players[self._players["max"] >= date - pd.Timedelta(days=ACTIVE_WINDOW_DAYS)])
        for pool in pools:
            for ids in self._matches_by_rule(pool, key):
                if len(ids) == 1:
                    return next(iter(ids))
                if len(ids) > 1:
                    logger.debug("Ambiguous name %r: %s", name, sorted(ids))
                    return None
        return None

    def map_pair(self, name0: str, name1: str, on_date: pd.Timestamp | None,
                 title: str = "") -> tuple[str | None, str | None]:
        """IDs for both outcomes of a market, or (None, None) unless both map to different players."""
        id0 = self.lookup(full_name_from_title(title, name0), on_date)
        id1 = self.lookup(full_name_from_title(title, name1), on_date)
        if id0 is None or id1 is None or id0 == id1:
            return None, None
        return id0, id1
