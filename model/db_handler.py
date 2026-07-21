"""Read-only MySQL/MariaDB access used by the simulation layer."""

from __future__ import annotations

import os
from typing import List, Optional
from urllib.parse import urlparse



class MySQLHandler:
    """Small read-only database client.

    A URI can be passed directly or supplied through the ``NBA_DB_URI``
    environment variable. Credentials should never be committed to the repository.
    """

    def __init__(self, uri: Optional[str] = None):
        uri = uri or os.getenv("NBA_DB_URI")
        if not uri:
            raise ValueError(
                "Missing database URI. Pass db_host/db_uri explicitly or set NBA_DB_URI."
            )
        parsed = urlparse(uri)
        if parsed.scheme not in {"mysql", "mariadb"}:
            raise ValueError("Database URI must use mysql:// or mariadb://")
        self.host = parsed.hostname
        self.username = parsed.username
        self.password = parsed.password
        self.port = parsed.port or 3306
        self.database = parsed.path.lstrip("/")
        if not self.host or not self.username or not self.database:
            raise ValueError("Database URI must include host, username, and database name.")
        try:
            import mysql.connector
        except ImportError as exc:
            raise ImportError("Install mysql-connector-python to use database-backed simulation.") from exc
        self._mysql_connector = mysql.connector
        self.connection = mysql.connector.connect(
            host=self.host,
            user=self.username,
            port=self.port,
            password=self.password,
            database=self.database,
        )

    def disconnect(self) -> None:
        if self.connection and self.connection.is_connected():
            self.connection.close()

    def execute_query(self, query: str, params=None):
        cursor = self.connection.cursor()
        try:
            cursor.execute(query, params or ())
            return cursor
        except self._mysql_connector.Error as exc:
            cursor.close()
            raise ConnectionError(f"Database query failed: {exc}") from exc

    def read(
        self,
        table: str,
        selection: Optional[str] = "*",
        conditions: Optional[str] = None,
    ) -> List:
        """Read rows from a trusted local research database.

        ``table`` and ``conditions`` are generated internally by the simulation code.
        Do not expose this method directly to untrusted user input.
        """
        query = f"SELECT {selection} FROM {table}"
        if conditions:
            query += f" WHERE {conditions}"
        cursor = self.execute_query(query)
        rows = [tuple(col[0] for col in cursor.description)]
        rows.extend(cursor.fetchall())
        cursor.close()
        return rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disconnect()
