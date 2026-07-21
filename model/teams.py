"""Team identifiers used by the simulation and example scripts.

The values contain only descriptive names, common abbreviations, and city labels.
The enumeration provides the team names and abbreviations used by the simulator.
"""

from enum import Enum


class Teams(Enum):
    ATLANTA_HAWKS = ("Atlanta Hawks", "ATL", "Atlanta")
    BOSTON_CELTICS = ("Boston Celtics", "BOS", "Boston")
    BROOKLYN_NETS = ("Brooklyn Nets", "BKN", "Brooklyn")
    NEW_JERSEY_NETS = ("New Jersey Nets", "NJN", "New Jersey")
    CHARLOTTE_HORNETS = ("Charlotte Hornets", "CHA", "Charlotte")
    CHARLOTTE_BOBCATS = ("Charlotte Bobcats", "CHA", "Charlotte")
    CHICAGO_BULLS = ("Chicago Bulls", "CHI", "Chicago")
    CLEVELAND_CAVALIERS = ("Cleveland Cavaliers", "CLE", "Cleveland")
    DALLAS_MAVERICKS = ("Dallas Mavericks", "DAL", "Dallas")
    DENVER_NUGGETS = ("Denver Nuggets", "DEN", "Denver")
    DETROIT_PISTONS = ("Detroit Pistons", "DET", "Detroit")
    GOLDEN_STATE_WARRIORS = ("Golden State Warriors", "GSW", "Golden State")
    HOUSTON_ROCKETS = ("Houston Rockets", "HOU", "Houston")
    INDIANA_PACERS = ("Indiana Pacers", "IND", "Indiana")
    LOS_ANGELES_CLIPPERS = ("Los Angeles Clippers", "LAC", "L.A. Clippers")
    LOS_ANGELES_LAKERS = ("Los Angeles Lakers", "LAL", "L.A. Lakers")
    MEMPHIS_GRIZZLIES = ("Memphis Grizzlies", "MEM", "Memphis")
    MIAMI_HEAT = ("Miami Heat", "MIA", "Miami")
    MILWAUKEE_BUCKS = ("Milwaukee Bucks", "MIL", "Milwaukee")
    MINNESOTA_TIMBERWOLVES = ("Minnesota Timberwolves", "MIN", "Minnesota")
    NEW_ORLEANS_PELICANS = ("New Orleans Pelicans", "NOP", "New Orleans")
    NEW_ORLEANS_HORNETS = ("New Orleans Hornets", "NOH", "New Orleans")
    NEW_YORK_KNICKS = ("New York Knicks", "NYK", "New York")
    OKLAHOMA_CITY_THUNDER = ("Oklahoma City Thunder", "OKC", "Oklahoma City")
    SEATTLE_SUPERSONICS = ("Seattle SuperSonics", "SEA", "Seattle")
    ORLANDO_MAGIC = ("Orlando Magic", "ORL", "Orlando")
    PHILADELPHIA_76ERS = ("Philadelphia 76ers", "PHI", "Philadelphia")
    PHOENIX_SUNS = ("Phoenix Suns", "PHX", "Phoenix")
    PORTLAND_TRAIL_BLAZERS = ("Portland Trail Blazers", "POR", "Portland")
    SACRAMENTO_KINGS = ("Sacramento Kings", "SAC", "Sacramento")
    SAN_ANTONIO_SPURS = ("San Antonio Spurs", "SAS", "San Antonio")
    TORONTO_RAPTORS = ("Toronto Raptors", "TOR", "Toronto")
    UTAH_JAZZ = ("Utah Jazz", "UTA", "Utah")
    WASHINGTON_WIZARDS = ("Washington Wizards", "WAS", "Washington")
    WASHINGTON_BULLETS = ("Washington Bullets", "WSB", "Washington")

    def __init__(self, full_name: str, short_name: str, city_name: str):
        self.full_name = full_name
        self.short_name = short_name
        self.city_name = city_name

    @classmethod
    def from_full_name(cls, full_name: str):
        for team in cls:
            if team.full_name == full_name:
                return team
        raise ValueError(f"No team found with full name: {full_name}")

    @classmethod
    def from_short_name(cls, short_name: str):
        for team in cls:
            if team.short_name == short_name:
                return team
        raise ValueError(f"No team found with short name: {short_name}")

    @classmethod
    def from_city_name(cls, city_name: str):
        for team in cls:
            if team.city_name == city_name:
                return team
        raise ValueError(f"No team found with city name: {city_name}")
