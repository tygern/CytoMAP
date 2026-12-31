"""Make changes in any order, and compare with a separate account of what should be out of date."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import App, box, cells, current, equation, refused, region, reopened, save, scan

from cytomap.core.sample import Sample

DIRECT = {
    "R": ["M"],
    "Sub": ["N", "R"],
    "Typed": ["N", "T"],
    "D": ["T", "scale"],
    "High": ["D"],
    "Both": ["D", "High"],
    "Mix": ["D", "M"],
    "Deep": ["N", "Both"],
    "Axis": ["P 1"],
    "Own": ["E"],
}
"""What each uses. M and N are channels, T a cell type, P a reduction and E made for the scan."""


SCANNED = ("D", "High", "Both", "Mix", "Own")


DIVIDED = [name for name in DIRECT if name not in SCANNED]


LETTERS = "MNTE"


class Watched:
    """Makes changes, and works out from the columns themselves what should be out of date."""

    def __init__(self, seed: int) -> None:
        self.random = np.random.default_rng(seed)
        samples = [
            cells(name, X=[0, 1, 50, 51, 52, 53, 54, 55, 90, 91], Keep=range(10),
                  **{c: self.random.permutation(10) + 1 for c in "MN"})
            for name in "AB"
        ]  # fmt: skip
        self.app = App(*samples)
        self.names = {n: {name: name for name in LETTERS} for n in self.app.project.samples}
        """What each sample calls what was called this at first."""
        self.called: dict[str, dict[str, str]] = {}
        """What models call these."""
        self.app.ok(
            "neighbourhoods.cell_types_from_values",
            channel="Keep",
            groups=[{"name": "Most", "values": "2 to 9"}],
        )
        for n in self.names:
            self.draw(n, "T", 60)
            self.draw(n, "C", 60)
        self.stale: set[str] = set()
        self.seen: dict[tuple[str, int, Any], Any] = {}
        """What each held when regions were found or used there. Centres are lists of types."""
        self.trained: dict[str, list[int]] = {}
        self.parents: dict[str, dict[str, Any]] = {}
        self.scans: dict[int, Any] = {}
        """The cells that were at the centres, or None for all of them."""
        self.centres: dict[int, tuple[str, ...]] = {}
        """Which types those were."""
        self.chosen: set[tuple[str, int]] = set()
        """Models, and the samples where they were found from chosen centres."""
        self.old_scans: set[int] = set()
        self.runs: dict[int, bytes] = {}
        """Everything that the run which made P placed."""
        self.reduce(True)
        for n in self.names:
            self.scan(n, False)
            self.make_own(n, 1)
        for name in DIRECT:
            assert self.find(name)

    # What the project holds, read without anything that keeps track of it

    def sample(self, number: int) -> Sample:
        return self.app.project.samples[number]

    def labels(self, number: int, model: str) -> Any:
        sample = self.sample(number)
        table = sample.neighbourhoods.get("cell") if model in SCANNED else sample
        return None if table is None else table.labels.get(model)

    def held(self, number: int, model: str, what: Any) -> Any:
        sample = self.sample(number)
        if what == "scale":
            return sample.microns
        if isinstance(what, tuple):
            return np.any([sample.gates[(name,)] for name in what], axis=0)
        if what == "E":
            table = sample.neighbourhoods.get("cell")
            return table and table.channels.get(self.called[model][what])
        if what == "T":
            return sample.gates.get((self.called[model]["T"],))
        if what == "P 1":
            return sample.channels.get(what)
        if what in "MN":
            values = sample.channels.get(self.called[model][what])
            typed = self.held(number, model, "T") if model == "Typed" else slice(None)
            return None if values is None or typed is None else values[typed]
        table = sample.neighbourhoods.get("cell") if model in SCANNED else sample
        return table.labels.get(what, 0) if table else 0

    def matches(self, key: tuple[str, int, Any]) -> bool:
        model, number, what = key
        now = self.held(number, model, what)
        if now is None:  # It has gone along with the regions, so far.
            return True
        return np.array_equal(now, self.seen[key], equal_nan=True)

    def identity(self, name: str) -> Any:
        """Differs if a parent would divide other cells differently."""
        model = self.app.project.models[name]
        if name in ("High", "Both"):
            return [self.parents[name], list(model.shown)]
        assert model.centres is not None
        return [model.centres.tolist(), list(model.shown)]

    def expected(self) -> set[str]:
        for number, chosen in self.scans.items():
            if chosen is not None and not np.array_equal(
                self.held(number, "", self.centres[number]), chosen
            ):
                self.old_scans.add(number)
        for name, inputs in DIRECT.items():
            mine = [key for key in self.seen if key[0] == name]
            if not all(map(self.matches, mine)):
                self.stale.add(name)
            if any(
                self.identity(parent) != was for parent, was in self.parents.get(name, {}).items()
            ):
                self.stale.add(name)
            if self.stale & set(inputs):
                self.stale.add(name)
        return self.stale

    # Keeping track of it here

    def look(self, name: str, number: int) -> None:
        if self.labels(number, name) is not None:
            centred = name in SCANNED and self.scans.get(number) is not None
            chosen = [self.centres[number]] if centred else []
            for what in DIRECT[name] + chosen:
                if (held := self.held(number, name, what)) is not None:
                    self.seen[name, number, what] = np.copy(held)

    def forget(self, number: int, *models: str) -> None:
        """Regions have gone, but what the model was trained on still matters."""
        for key in list(self.seen):
            model, n, what = key
            kept = number in self.trained[model] and what not in DIRECT
            if isinstance(what, tuple):  # Maybe only used on these centres, not found from them.
                kept &= (model, n) in self.chosen
            if n == number and model in models and not kept:
                del self.seen[key]

    def rows_change(self, number: int, change: Any) -> None:
        self.expected()
        same = [key for key in self.seen if key[1] == number and self.matches(key)]
        change()
        self.scans.pop(number, None)
        self.old_scans.discard(number)
        self.forget(number, *SCANNED, *(["Deep"] if self.labels(number, "Deep") is None else []))
        for key in same:
            held = self.held(number, key[0], key[2])
            if key in self.seen and key[2] != "Both" and held is not None:
                self.seen[key] = np.copy(held)

    # Changes

    def draw(self, number: int, name: str, right: float) -> None:
        body = {"name": name, "samples": [number], "vertices": box(-1, right), "replace": True}
        axes = {"x": {"name": "X"}, "y": {"name": "Y"}}
        assert self.app.client.post("/api/gates", json=body | axes).status_code == 200

    def reduce(self, together: bool) -> None:
        first = list(self.names)[:2]
        for some in [first] if together else [[n] for n in first]:
            if len({(self.names[n]["M"], self.names[n]["N"]) for n in some}) > 1:
                return
            channels = [{"name": self.names[some[0]][c]} for c in "MN"]
            self.app.ok("embeddings.reduce", samples=some, data="cells", channels=channels,
                        name="P", method="Principal components")  # fmt: skip
            placed = b"".join(self.sample(n).channels["P 1"].tobytes() for n in some)
            self.runs |= dict.fromkeys(some, placed)

    def make_own(self, number: int, times: int) -> None:
        name, m = self.names[number]["E"], self.names[number]["M"]
        text = f"[{m} (average)] * {times}"
        equation(self.app, name, text, data="cell", samples=[number])

    def scan(self, number: int, some: bool) -> None:
        both = some and self.random.integers(2)
        self.centres[number] = ("C", self.names[number]["T"]) if both else ("C",)
        centres = [{"path": [name]} for name in self.centres[number]] if some else []
        scan(self.app, samples=[number], centres=centres)
        self.scans[number] = np.copy(self.held(number, "", self.centres[number])) if some else None
        self.old_scans.discard(number)
        if self.seen:
            self.forget(number, *SCANNED)

    def find(self, name: str) -> bool:
        self.expected()
        first = list(self.names)[:2]
        parents = [p for p in DIRECT[name] if p in DIRECT]
        calls = [{k: self.names[n][k] for k in DIRECT[name] if k in LETTERS} for n in first]
        if calls[0] != calls[1] or any(self.labels(n, p) is None for n in first for p in parents):
            return False
        (n, m, t), options = (calls[0].get(k) for k in "NMT"), {"name": name}
        channels = {"R": [m], "Sub": [n], "Typed": [n], "Deep": [n], "Mix": ["D", m]}
        channels |= {"Axis": ["P 1"], "Own": [calls[0].get("E")]}
        called, self.called[name] = self.called.get(name, {}), calls[0]
        if name == "Own" and any(self.held(n, name, "E") is None for n in first):
            self.called[name] = called
            return False
        if name == "High":
            x = {"kind": "label", "name": "D"}
            region(self.app, name, data="cell", x=x, samples=first, vertices=box(1.5, 2.5),
                   replace=True)  # fmt: skip
        elif name == "Both":
            self.app.client.delete("/api/models/Both")
            self.stale.add("Deep")
            self.app.ok("neighbourhoods.combine", samples=None, models=["D", "High"], name="Both")
        else:
            options |= {
                "samples": first, "replace": True, "algorithm": "k-means",
                "number": "Choose myself", "n_clusters": 2, "counts": "Density",
                "data": "cell" if name in SCANNED else "cells",
                "channels": [{"name": c} for c in channels.get(name, [])],
                "cell_types": [{"path": [t]}] if name in ("Typed", "D") else [],
                "within_model": {"Sub": "R", "Deep": "Both"}.get(name, ""),
                "intensities": "Sum" if name in ("Axis", "Own") else "Fraction of maximum",
            }  # fmt: skip
            allowed = not (name in SCANNED and self.old_scans & {*first})
            allowed &= name not in SCANNED or {*first} <= self.scans.keys()
            allowed &= name != "Axis" or self.runs[first[0]] == self.runs[first[1]]
            done = self.app.run("neighbourhoods.cluster", **options)
            assert (done["status"] == "done") == allowed or "Not enough" in done["message"], done
            if done["status"] != "done":
                self.called[name] = called
                return False
        if name == "Axis":
            self.trained_run = self.runs[first[0]]
        self.stale.discard(name)
        self.seen = {key: was for key, was in self.seen.items() if key[0] != name}
        self.trained[name] = [] if name == "Both" else first
        self.parents[name] = {parent: self.identity(parent) for parent in parents}
        for number in self.names:
            self.look(name, number)
        self.chosen = {(model, n) for model, n in self.chosen if model != name}
        self.chosen |= {key[:2] for key in self.seen if key[0] == name and key[1] in first
                        and isinstance(key[2], tuple)}  # fmt: skip
        return True

    def use(self, name: str, number: int) -> None:
        """Use a model on one sample, which must work only if everything means the same there."""
        fits = name not in self.expected()
        fits &= all(self.held(number, name, w) is not None for w in self.called[name])
        fits &= all(self.labels(number, p) is not None for p in DIRECT[name] if p in DIRECT)
        if name in SCANNED:
            fits &= number in self.scans and number not in self.old_scans
        fits &= name != "Axis" or self.runs.get(number) == self.trained_run
        done = self.app.run("neighbourhoods.apply_model", model=name, samples=[number])
        assert (done["status"] == "done") == fits, (name, number, done["message"], self.names)
        if fits:
            self.look(name, number)

    def columns(self, number: int, letter: str) -> Any:
        """Everything of the kind that the letter is, by name."""
        sample = self.sample(number)
        if letter == "T":
            return {path[0]: gate for path, gate in sample.gates.items()}
        table = sample.neighbourhoods.get("cell")
        return sample.channels if letter in "MN" else table.channels if table else {}

    def rename(self, number: int, letter: str, everywhere: bool, new: str = "") -> None:
        old = self.names[number][letter]
        having = [n for n in self.names if old in self.columns(n, letter)]
        if number not in having:
            return
        some = having if everywhere else [number]
        if not new:
            taken = {name for n in some for k in "MTE" for name in self.columns(n, k)}
            theirs = [names[letter] for names in self.names.values()]  # The same as others have.
            names = [*theirs[:: 1 if self.random.integers(2) else len(theirs)],
                     *(letter + end for end in ("", "x", "y", "z", "xx", "yy"))]  # fmt: skip
            new = next(name for name in names if name not in taken)
        follows = some == having and not any(new in self.columns(n, letter) for n in self.names)
        using = {name for name, called in self.called.items() if called.get(letter) == old}
        if letter in "MN":
            using |= {name for name, called in self.called.items() if old in called.values()}
        if using:
            self.expected()

        path, body = "/api/channels", {"samples": some, "name": old, "new_name": new}
        if letter == "E":
            body["data"] = "cell"
        if letter == "T":
            path, body = "/api/gates/rename", {"samples": some, "path": [old], "name": new}
        response = self.app.client.post(path, json=body)
        asks = not follows and bool(using - self.stale)
        assert response.status_code == (409 if asks else 200), (letter, old, new, response.text)
        if asks:
            assert response.json()["can_replace"] and old in self.columns(number, letter)
            assert set(DIRECT) - current(self.app) == self.stale
            response = self.app.client.post(path, json=body | {"agreed": True})
            assert response.status_code == 200, response.text
        if follows:
            for name in using:
                self.called[name] = {
                    k: new if v == old else v for k, v in self.called[name].items()
                }
        else:
            self.stale |= using
        for n in self.names if follows else some:
            for k in "MN" if letter in "MN" else letter:
                if self.names[n][k] == old:
                    self.names[n][k] = new
            if letter == "T":

                def moved(what: Any) -> Any:
                    if not isinstance(what, tuple):
                        return what
                    return tuple(new if name == old else name for name in what)

                self.centres[n] = moved(self.centres.get(n, ()))
                self.seen = {(m, i, moved(w) if i == n else w): v
                             for (m, i, w), v in self.seen.items()}  # fmt: skip

    def change(self) -> str:
        number = int(self.random.choice(list(self.names)))
        letter = str(self.random.choice(["M", "N"]))
        actual, t = self.names[number][letter], self.names[number]["T"]
        choice = int(self.random.integers(32))
        if choice == 0:
            equation(self.app, actual, f"11 - [{actual}]", samples=[number])
        elif choice == 1:
            equation(self.app, actual, f"[{actual}] + 0", samples=[number])
        elif choice == 2:
            equation(self.app, "Other", f"[X] * {self.random.integers(9)}")
        elif choice in (3, 4):
            self.rename(number, str(self.random.choice([*LETTERS])), bool(self.random.integers(3)))
        elif choice == 5:
            self.draw(number, t, float(self.random.choice([60, 61, 90.5])))
        elif choice == 6:
            self.draw(number, "C", float(self.random.choice([60, 61, 90.5])))
        elif choice == 7:
            microns = float(self.random.choice([1, 1, 2]))
            self.app.client.patch(f"/api/samples/{number}", json={"microns": microns})
        elif choice in (8, 9):
            name = str(self.random.choice(["R", "D", "Both"]))
            groups = [
                {"name": f"{i}", "regions": f"{i}", "colour": "#ff0000"}
                for i in range(1, self.app.project.models[name].n_clusters + 1)
            ][:: 1 if choice == 8 else -1]
            options = {"model": name, "name": name, "replace": True, "groups": groups}
            self.app.ok("neighbourhoods.annotate", samples=None, **options)
        elif choice == 10 and len(self.names) < 5:
            self.app.ok("manage.new_sample", samples=[number], cell_types=[{"path": ["Most"]}])
            made = max(self.app.project.samples)
            self.names[made] = dict(self.names[number])
            if number in self.runs:
                self.runs[made] = self.runs[number]
            for name in DIVIDED:
                self.look(name, made)
        elif choice in (21, 22) and len(self.names) < 5:
            self.merge()
        elif choice == 23:  # Drawing on what separate runs made is refused.
            first = list(self.names)[:2]
            alike = self.runs[first[0]] == self.runs[first[1]]
            axes = {"x": {"name": "P 1"}, "y": {"name": "P 2"}, "replace": True}
            body = {"name": "Drawn", "samples": first, "vertices": box(-9, 9)} | axes
            assert self.app.client.post("/api/gates", json=body).is_success == alike
        elif choice == 24:
            self.exchange(number)
        elif choice in (25, 26):
            self.expected()
            if number in self.scans and number not in self.old_scans:
                self.make_own(number, int(self.random.choice([1, 1, 2])))
                self.use("Own", number)
        elif choice == 11:
            self.use(str(self.random.choice(["R", "Typed", "D", "Axis", "Own"])), number)
        elif choice in (12, 13):
            self.scan(number, choice == 13)
            self.use("D", number)
        elif choice == 14:
            self.reduce(bool(self.random.integers(2)))
        elif choice == 15:
            mask = f"[{actual}] * [{t}] + (1 - [{t}]) * ([{actual}] + 1)"
            equation(self.app, actual, mask, samples=[number])
        elif choice == 16:
            self.rows_change(number, lambda: self.add(number))
        elif choice == 17:
            self.rows_change(
                number, lambda: self.app.ok("manage.remove_unclassified", samples=[number])
            )
        elif choice == 18 and "T" not in {*self.names[number].values()}:
            self.draw(number, "T", 5)  # Not what was called this before.
        else:
            ready = [m for m, inputs in DIRECT.items() if not self.stale & set(inputs)]
            old = [m for m in ready if m in self.stale]
            self.find(str(self.random.choice(old or ready)))
        return f"{choice} {letter} {number}"

    def exchange(self, number: int) -> None:
        """Two channels take each other's names, one at a time."""
        m, n = (self.names[number][k] for k in "MN")
        everywhere = bool(self.random.integers(4))
        if any({names["M"], names["N"]} != {m, n} for names in self.names.values()):
            return
        for old, new in ((m, "Between"), (n, m), ("Between", n)):
            letter = next(k for k in "MN" if self.names[number][k] == old)
            self.rename(number, letter, everywhere, new)

    def merge(self) -> None:
        some = [int(n) for n in self.random.choice(list(self.names), 2, replace=False)]
        if len({self.sample(n).microns for n in some}) > 1:
            return
        a, b = (self.names[n] for n in some)
        if {a["M"], a["N"]} != {b["M"], b["N"]}:  # Channels that only one has would be left out.
            return
        self.expected()
        self.app.ok("manage.merge_samples", samples=some, name="Merged")
        made = max(self.app.project.samples)
        self.names[made] = dict(a)
        alike = self.runs.get(some[0]) == self.runs.get(some[1])
        assert ("P 1" in self.sample(made).channels) == (alike and some[0] in self.runs)
        if alike and some[0] in self.runs:
            self.runs[made] = self.runs[some[0]]
        for name in DIVIDED:
            self.look(name, made)

    def add(self, number: int) -> None:
        self.added = getattr(self, "added", 200) + 50
        m, n = (self.names[number][k] for k in "MN")
        file = self.folder / "add.csv"
        file.write_text(f"X,Y,Z,{m},{n}\n{self.added},0,0,3,4\n")
        self.app.ok("manage.add_type", samples=[number], file=str(file), name=f"New {self.added}")

    folder: Path

    def check_names(self) -> None:
        """Models use the names that things have now."""
        for name, called in self.called.items():
            options = self.app.project.models[name].options
            used = [c["name"] for c in options.get("channels", [])]
            used += ["/".join(c["path"]) for c in options.get("cell_types", [])]
            assert {*called.values()} <= {*used}, (name, used, called)
            assert len(used) == len({*used})

    def check_imported(self) -> None:
        """Only the models, in a workspace with another sample, divide it by their centres."""
        save(self.app, self.folder, "models", overwrite=True)
        model = self.app.project.models["R"]
        name, values = model.options["channels"][0]["name"], np.arange(1, 9)
        other = App(cells("Other", X=range(8), **{name: values}))
        path = {"path": str(self.folder / "models.cytomap")}
        assert other.client.post("/api/models/import", json=path).status_code == 200
        assert current(other) == current(self.app)
        assert refused(other, "R") == ("R" in self.stale)
        if "R" not in self.stale:
            far = np.abs(values[:, None] / 8 - np.ravel(model.centres))
            clear = np.ptp(far, axis=1) > 1e-9
            near = np.array(model.shown)[far.argmin(axis=1)]
            found = other.project.samples[0].labels["R"]
            np.testing.assert_array_equal(found[clear], near[clear])

    def check_added(self) -> None:
        """Adding a copy of the workspace says the same of its own regions, and of no others."""
        app = reopened(self.app, self.folder)
        path = {"path": str(self.folder / "again.cytomap")}
        assert app.client.post("/api/project/add", json=path).status_code == 200
        now = current(self.app)
        assert current(app) == now | {f"{name} (2)" for name in now}
        first = list(app.project.samples)[0]
        equation(app, "P 1", "[X] * 3", samples=[first])
        assert current(app) == (now - {"Axis"}) | {f"{name} (2)" for name in now}


@pytest.mark.parametrize("seed", range(12))
def test_only_what_could_differ_is_out_of_date(seed: int, tmp_path: Path) -> None:
    watched, done = Watched(seed), []
    watched.folder = tmp_path
    for step in range(40):
        done.append(watched.change())
        assert set(DIRECT) - current(watched.app) == watched.expected(), done
        for number, sample in watched.app.project.samples.items():
            assert bool(sample.warnings) == (number in watched.old_scans), done
        watched.check_names()
        if step % 10 == 9:
            watched.check_imported()
            watched.check_added()
            app = reopened(watched.app, tmp_path)
            again = dict(zip(watched.app.project.samples, app.project.samples, strict=True))
            watched.app = app
            watched.names = {again[n]: names for n, names in watched.names.items()}
            watched.centres = {again[n]: types for n, types in watched.centres.items()}
            watched.scans = {again[n]: scan for n, scan in watched.scans.items()}
            watched.runs = {again[n]: run for n, run in watched.runs.items()}
            watched.chosen = {(m, again[n]) for m, n in watched.chosen}
            watched.old_scans = {again[n] for n in watched.old_scans}
            watched.trained = {m: [again[n] for n in some] for m, some in watched.trained.items()}
            watched.seen = {(m, again[n], w): was for (m, n, w), was in watched.seen.items()}
