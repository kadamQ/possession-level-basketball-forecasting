-- Empty schema for the public research release.

CREATE TABLE IF NOT EXISTS schedule (
    id INT PRIMARY KEY,
    date DATE NOT NULL,
    visitor_team VARCHAR(255) NOT NULL,
    visitor_pts INT NOT NULL,
    home_team VARCHAR(255) NOT NULL,
    home_pts INT NOT NULL,
    ot VARCHAR(32) NULL,
    attendance INT NULL,
    arena VARCHAR(255) NULL,
    game_type VARCHAR(64) NOT NULL
);

CREATE TABLE IF NOT EXISTS team_regular (
    id INT AUTO_INCREMENT PRIMARY KEY,
    team VARCHAR(255) NOT NULL,
    season VARCHAR(255) NOT NULL,
    TS FLOAT NULL,
    eFG FLOAT NULL,
    TotalS FLOAT NULL,
    ORB FLOAT NOT NULL,
    DRB FLOAT NULL,
    TRB FLOAT NULL,
    AST FLOAT NULL,
    TOV FLOAT NULL,
    STL FLOAT NULL,
    BLK FLOAT NULL,
    PPS FLOAT NULL,
    FIC40 FLOAT NULL,
    ORtg FLOAT NULL,
    DRtg FLOAT NULL,
    eDiff FLOAT NULL,
    Poss FLOAT NULL,
    Pace FLOAT NOT NULL,
    UNIQUE KEY uq_team_regular (team, season)
);

CREATE TABLE IF NOT EXISTS team_playoff LIKE team_regular;

CREATE TABLE IF NOT EXISTS player_regular_home (
    id INT AUTO_INCREMENT PRIMARY KEY,
    player VARCHAR(255) NOT NULL,
    season VARCHAR(255) NOT NULL,
    team VARCHAR(32) NOT NULL,
    GP INT NOT NULL,
    MPG FLOAT NOT NULL,
    PPG FLOAT NOT NULL,
    FGM FLOAT NOT NULL,
    FGA FLOAT NOT NULL,
    FGpercent FLOAT NOT NULL,
    `3PM` FLOAT NOT NULL,
    `3PA` FLOAT NOT NULL,
    `3Ppercent` FLOAT NOT NULL,
    FTM FLOAT NOT NULL,
    FTA FLOAT NOT NULL,
    FTpercent FLOAT NOT NULL,
    ORB FLOAT NOT NULL,
    DRB FLOAT NOT NULL,
    RPG FLOAT NOT NULL,
    APG FLOAT NOT NULL,
    SPG FLOAT NOT NULL,
    BPG FLOAT NOT NULL,
    TOV FLOAT NOT NULL,
    PF FLOAT NOT NULL,
    position VARCHAR(8) NOT NULL,
    depth VARCHAR(8) NOT NULL,
    UNIQUE KEY uq_player_regular_home (player, season, team)
);

CREATE TABLE IF NOT EXISTS player_regular_away LIKE player_regular_home;
CREATE TABLE IF NOT EXISTS player_playoff_home LIKE player_regular_home;
CREATE TABLE IF NOT EXISTS player_playoff_away LIKE player_regular_home;

CREATE TABLE IF NOT EXISTS individual_games_regular (
    id INT AUTO_INCREMENT PRIMARY KEY,
    player VARCHAR(255) NOT NULL,
    date DATE NOT NULL,
    team VARCHAR(32) NOT NULL,
    MIN TIME NULL,
    PTS INT NOT NULL,
    FGM INT NOT NULL,
    FGA INT NOT NULL,
    `3PM` INT NOT NULL,
    `3PA` INT NOT NULL,
    FTM INT NOT NULL,
    FTA INT NOT NULL,
    ORB INT NOT NULL,
    DRB INT NOT NULL,
    REB INT NOT NULL,
    AST INT NOT NULL,
    STL INT NOT NULL,
    BLK INT NOT NULL,
    TOV INT NOT NULL,
    PF INT NOT NULL,
    UNIQUE KEY uq_individual_regular (player, date, team)
);

CREATE TABLE IF NOT EXISTS individual_games_playoff LIKE individual_games_regular;
