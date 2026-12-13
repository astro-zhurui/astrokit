"""Indexed access to Gaia DR4 GaiaSource and Dr3Neighbourhood shards."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import astropy.units as u
import healpy as hp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm.std import tqdm

from astrokit.toolbox.match import fast_match

__all__ = ["GaiaDR4"]

PAIR_COLUMNS = [
    "dr3_source_id", "source_id", "angular_distance", "magnitude_difference",
    "proper_motion_propagation", "probable_match",
]


def read_index(directory, name):
    """Check the catalogue's disjoint DR4 intervals, in source order."""
    df_index = pd.read_parquet(directory / f"{name}_summary.parquet")
    df_index = df_index.sort_values("source_id_min", ignore_index=True)
    paths = [directory / name / rel for rel in df_index.relative_path]
    if not paths:
        raise ValueError(f"Empty {name} index")
    verified = "verified" in df_index and df_index.verified.isin([True]).all()
    if not verified:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    low = df_index.source_id_min.to_numpy(np.int64)
    high = df_index.source_id_max.to_numpy(np.int64)
    if np.any(low > high) or np.any(low[1:] <= high[:-1]):
        raise ValueError(f"Invalid DR4 source_id intervals in {name}")
    return df_index, paths


def source_ids_sorted(values):
    """Reject float IDs before precision loss can affect an association."""
    values = np.atleast_1d(np.asarray(values))
    if values.size and (values.dtype.kind not in "iu"
                        or values.max() > np.iinfo(np.int64).max):
        raise TypeError("Gaia source IDs must be signed 64-bit integers")
    return np.unique(values.astype(np.int64, copy=False))


def row_groups(parquet, key, targets, shift=0):
    """Yield groups intersecting sorted IDs or nested HEALPix pixels."""
    index = parquet.schema.names.index(key)
    for i in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(i).column(index).statistics
        if stats is None or not stats.has_min_max:
            yield i
            continue
        left = targets.searchsorted(stats.min >> shift)
        if left < len(targets) and targets[left] <= stats.max >> shift:
            yield i


def run_shards(jobs, read, workers, show_progress):
    """Read selected shards in deterministic order with bounded concurrency."""
    with ThreadPoolExecutor(max_workers=workers or 4) as pool:
        parts = pool.map(read, jobs, buffersize=2 * (workers or 4))
        for tables in tqdm(
            parts, total=len(jobs), ascii=" >=", file=sys.stdout,
            mininterval=1, disable=not show_progress or not sys.stdout.isatty(),
            leave=False, dynamic_ncols=True,
        ):
            yield from tables


def as_frame(tables, schema, columns):
    """Preserve nullable integer identifiers, including winning source IDs."""
    table = pa.concat_tables(tables) if tables else schema.empty_table()
    if columns is not None:
        table = table.select(columns)
    types = {
        pa.bool_(): pd.BooleanDtype(), pa.int32(): pd.Int32Dtype(),
        pa.int64(): pd.Int64Dtype(),
    }
    df_result = table.to_pandas(ignore_metadata=True, types_mapper=types.get)
    for name in ("source_id", "dr3_source_id"):
        if name in df_result:
            if table[name].null_count:
                raise ValueError(f"Missing Gaia identifier in {name}")
            df_result[name] = df_result[name].astype(np.int64)
    return df_result


class GaiaDR4:
    """Local Gaia DR4 catalogue with optional DR3 identity transfer.

    Parameters
    ----------
    dir_gaia : path-like
        Root containing the summaries and catalogue subdirectories.
    """

    def __init__(self, dir_gaia):
        self.dir_gaia = Path(dir_gaia)
        self.summary, self.paths = read_index(self.dir_gaia, "GaiaSource")
        self.sid_min = self.summary.source_id_min.to_numpy(np.int64)
        self.sid_max = self.summary.source_id_max.to_numpy(np.int64)
        self.hpx8_start = self.sid_min >> 43
        self.hpx8_end = self.sid_max >> 43
        assert np.all(np.diff(self.hpx8_start) >= 0)
        assert np.all(np.diff(self.hpx8_end) >= 0)
        self.neighbours = None
        if (self.dir_gaia / "Dr3Neighbourhood_summary.parquet").exists():
            self.neighbours, self.pair_paths = read_index(
                self.dir_gaia, "Dr3Neighbourhood"
            )
            self.dr3_index = self.neighbours.sort_values("dr3_source_id_min")

    def cone_plan(self, ra, dec, radius_rad, padding_arcsec=120.0):
        """Map shards to query rows and padded level-8 source pixels.

        Parameters
        ----------
        ra, dec : array-like
            ICRS coordinates in degrees.
        radius_rad : float
            Exact cone radius in radians.
        padding_arcsec : float
            Extra margin for motion across source ID pixel boundaries.
        """
        ra, dec = np.broadcast_arrays(
            np.atleast_1d(ra).astype(float), np.atleast_1d(dec).astype(float)
        )
        if ra.ndim != 1 or not np.isfinite(radius_rad) or radius_rad <= 0:
            raise ValueError("Expected 1D coordinates and a positive radius")
        if not (np.isfinite(ra) & (np.abs(dec) <= 90)).all():
            raise ValueError("Invalid sky coordinates")
        radius = min(np.pi, radius_rad + np.deg2rad(padding_arcsec / 3600))
        plan = defaultdict(list)
        vectors = hp.ang2vec(ra % 360, dec, lonlat=True)
        for start in range(0, len(ra), 50000):
            discs = [
                hp.query_disc(256, v, radius, inclusive=True, fact=4, nest=True)
                for v in vectors[start:start + 50000]
            ]
            pixels = np.concatenate(discs)
            rows = np.repeat(
                np.arange(len(discs)) + start, list(map(len, discs))
            )
            low = self.hpx8_end.searchsorted(pixels, side="left")
            high = self.hpx8_start.searchsorted(pixels, side="right")
            for offset in range((high - low).max(initial=0)):
                keep = np.flatnonzero(low + offset < high)
                ordered = keep[np.argsort(low[keep])]
                cuts = np.flatnonzero(np.diff(low[ordered])) + 1
                for block in np.split(ordered, cuts):
                    shard = low[block[0]] + offset
                    plan[shard].append((rows[block], pixels[block]))
        return {
            i: tuple(np.unique(np.concatenate(a)) for a in zip(*plan[i]))
            for i in sorted(plan)
        }

    def find_source_files(self, ra, dec, search_radius=60, max_workers=None,
                          show_progress=True):
        """Return relative paths for ICRS cones (degrees, radius in arcsec)."""
        radius = u.Quantity(search_radius, u.arcsec).to_value(u.rad)
        plan = self.cone_plan(ra, dec, radius)
        return self.summary.relative_path.iloc[list(plan)].tolist()

    def collect_matches(self, ra, dec, search_radius=60, columns=None,
                        max_workers=None, show_progress=True):
        """Collect unique Gaia sources inside any exact native-epoch cone.

        Parameters
        ----------
        ra, dec : array-like
            ICRS degrees at the Gaia reference epoch.
        search_radius : float or Quantity
            Radius in arcseconds or an angular quantity.
        columns : sequence of str, optional
            Output columns in requested order. Defaults to all fields.

        Returns
        -------
        pandas.DataFrame
            One row per source, even across overlapping cones.
        """
        radius = u.Quantity(search_radius, u.arcsec).to_value(u.arcsec)
        ra, dec = np.broadcast_arrays(np.atleast_1d(ra), np.atleast_1d(dec))
        plan = self.cone_plan(ra, dec, np.deg2rad(radius / 3600))
        fields = None if columns is None else list(dict.fromkeys(
            ["source_id", *columns]
        ))

        def read(i):
            rows, pixels = plan[i]
            tables = []
            with pq.ParquetFile(self.paths[i]) as parquet:
                for group in row_groups(parquet, "source_id", pixels, 43):
                    coords = parquet.read_row_group(
                        group, ["ra", "dec"], use_threads=False
                    )
                    lon, lat = (c.to_numpy() for c in coords.columns)
                    valid = np.flatnonzero(np.isfinite(lon) & (abs(lat) <= 90))
                    pairs = fast_match(
                        ra[rows], dec[rows], lon[valid], lat[valid], radius,
                        id_2=valid, mode="all", workers=1,
                    )
                    if len(pairs):
                        indices = np.unique(pairs.id_2[pairs.sep <= radius])
                        table = parquet.read_row_group(
                            group, fields, use_threads=False
                        )
                        tables.append(table.take(indices))
            return tables

        tables = list(run_shards(plan, read, max_workers, show_progress))
        return self.source_frame(tables, columns)

    def source_frame(self, tables, columns):
        """Deduplicate before dropping internal lookup columns."""
        schema = tables[0].schema if tables else pq.read_schema(self.paths[0])
        df_sources = as_frame(tables, schema, None)
        df_sources.drop_duplicates("source_id", inplace=True, ignore_index=True)
        return df_sources if columns is None else df_sources[list(columns)]

    def read_ids(self, ids, key, columns, workers, progress, bridge=False):
        """Select exact ID intersections on either catalogue axis."""
        ids = source_ids_sorted(ids)
        paths = self.pair_paths if bridge else self.paths
        fields = None if columns is None else list(dict.fromkeys(
            [key, *columns]
        ))
        df_index = self.neighbours if bridge else self.summary
        if key == "dr3_source_id":
            df_index = self.dr3_index
        left = ids.searchsorted(df_index[f"{key}_min"].to_numpy())
        right = ids.searchsorted(df_index[f"{key}_max"].to_numpy(), "right")
        jobs = [(paths[df_index.index[i]], ids[left[i]:right[i]])
                for i in np.flatnonzero(right > left)]

        def read(job):
            path, targets = job
            tables = []
            with pq.ParquetFile(path) as parquet:
                for group in row_groups(parquet, key, targets):
                    keys = parquet.read_row_group(
                        group, [key], use_threads=False
                    )
                    mask = pc.is_in(keys[key], value_set=pa.array(targets))
                    if pc.any(mask).as_py():
                        table = parquet.read_row_group(
                            group, fields, use_threads=False
                        )
                        tables.append(table.filter(mask))
            return tables

        tables = list(run_shards(jobs, read, workers, progress))
        if not bridge:
            return self.source_frame(tables, columns)
        if not tables:
            return pd.DataFrame({
                name: pd.Series(dtype=dtype)
                for name, dtype in zip(PAIR_COLUMNS, (
                    "int64", "int64", "float32", "float32", "boolean", "boolean"
                ))
            })
        return as_frame(tables, tables[0].schema, columns)

    def fetch_by_source_id(self, source_ids, columns=None, max_workers=None,
                           show_progress=True):
        """Read distinct GaiaSource rows in catalogue order.

        Parameters
        ----------
        source_ids : array-like of int
            DR4 identifiers. Float input is rejected to avoid rounding.
        columns : sequence of str, optional
            Output fields in requested order.

        Returns
        -------
        pandas.DataFrame
            One row per existing identifier.
        """
        return self.read_ids(
            source_ids, "source_id", columns, max_workers, show_progress
        )

    def bridge(self, ids, first, second, limit, workers, progress):
        """Count both sides against the catalogue, including unqueried IDs."""
        if self.neighbours is None:
            raise FileNotFoundError("Dr3Neighbourhood_summary.parquet")
        if not np.isfinite(limit) or limit < 0:
            raise ValueError("max_close_mas must be finite and non-negative")

        def candidates(values, key):
            df_pairs = self.read_ids(
                values, key, PAIR_COLUMNS, workers, progress, bridge=True
            )
            df_pairs["probable"] = df_pairs.probable_match.fillna(False)
            df_pairs["close"] = df_pairs.angular_distance.le(limit)
            return df_pairs.loc[df_pairs.probable | df_pairs.close].copy()

        df_result = candidates(ids, first)
        df_reverse = candidates(df_result[second], second)
        for key, df_edges in [(first, df_result), (second, df_reverse)]:
            target = "dr3" if key == "source_id" else "dr4"
            for rule in ("probable", "close"):
                counts = df_edges.groupby(key)[rule].sum()
                df_result[f"n_{target}_{rule}"] = (
                    df_result[key].map(counts).astype(np.int64)
                )
        columns = PAIR_COLUMNS.copy()
        for rule in ("probable", "close"):
            forward, reverse = f"n_dr4_{rule}", f"n_dr3_{rule}"
            flag = f"is_one_to_one_{rule}"
            df_result[flag] = (
                df_result[rule] & df_result[forward].eq(1)
                & df_result[reverse].eq(1)
            )
            columns.extend([forward, reverse, flag])
        return df_result[columns].reset_index(drop=True)

    def match_dr3_ids(self, dr3_source_ids, max_close_mas=60.0,
                      max_workers=None, show_progress=True):
        """Return probable or close pairs for DR3 IDs with global counts.

        Parameters
        ----------
        dr3_source_ids : array-like of int
            Gaia DR3 identifiers.
        max_close_mas : float
            Inclusive distance threshold in milliarcseconds.

        Returns
        -------
        pandas.DataFrame
            Pairs with independent probable and close one-to-one flags.
        """
        return self.bridge(
            dr3_source_ids, "dr3_source_id", "source_id", max_close_mas,
            max_workers, show_progress,
        )

    def match_dr4_ids(self, dr4_source_ids, max_close_mas=60.0,
                      max_workers=None, show_progress=True):
        """Return probable or close pairs for DR4 IDs with global counts.

        Parameters
        ----------
        dr4_source_ids : array-like of int
            Gaia DR4 identifiers.
        max_close_mas : float
            Inclusive distance threshold in milliarcseconds.

        Returns
        -------
        pandas.DataFrame
            Same pair columns and bidirectional counts as match_dr3_ids.
        """
        return self.bridge(
            dr4_source_ids, "source_id", "dr3_source_id", max_close_mas,
            max_workers, show_progress,
        )
