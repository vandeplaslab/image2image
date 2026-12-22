"""CLI."""

from __future__ import annotations

import sys
import typing as ty
from multiprocessing import freeze_support, set_start_method

import click
import koyo.compat  # noqa
from click_groups import GroupedGroup
from koyo.click import cli_parse_paths_sort, dev_options
from koyo.system import IS_MAC, IS_PYINSTALLER, is_installed

from image2image import __version__

AVAILABLE_TOOLS = [
    "annotate",
    "launcher",
    "register",
    "registration",
    "fiducials",
    "warp",
    "viewer",
    "crop",
    "elastix",
    "valis",
    "runner",
    "validate",
    "elastix3d",
    "serial",
    "fusion",
    "convert",
    "volume",
    "illumination",
    "stains",
    "merge",
    "napari",
]
# if IS_MAC_ARM and IS_PYINSTALLER:
#     AVAILABLE_TOOLS.pop(AVAILABLE_TOOLS.index("convert"))


class LazyGroupedGroup(GroupedGroup):
    """Grouped click group whose slow subcommands are imported only when they are needed."""

    def __init__(self, *args: ty.Any, **kwargs: ty.Any) -> None:
        super().__init__(*args, **kwargs)
        self.lazy_commands: dict[str, tuple[str, str]] = {}

    def add_lazy_command(self, name: str, import_path: str, help_group: str) -> None:
        """Register `name` to be imported from `import_path` ("module:attribute") on first use."""
        self.lazy_commands[name] = (import_path, help_group)

    def _load_lazy(self, name: str) -> click.Command | None:
        import importlib

        import_path, help_group = self.lazy_commands.pop(name)
        module_name, attr = import_path.split(":")
        command = getattr(importlib.import_module(module_name), attr, None)
        # e.g. 'valis' is None when its optional dependency is missing
        if command is not None:
            self.add_command(command, name=name, help_group=help_group)
        return command

    def list_commands(self, ctx: click.Context) -> ty.Iterable[str]:
        """List commands, loading lazy ones so the help shows only commands that are available."""
        for name in list(self.lazy_commands):
            self._load_lazy(name)
        return super().list_commands(ctx)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        """Return the command, importing it first if it is lazy."""
        cmd_name = self.resolve_alias(cmd_name)
        if cmd_name in self.lazy_commands:
            self._load_lazy(cmd_name)
        return super().get_command(ctx, cmd_name)


def _cli_setup(
    verbosity: float, no_color: bool, info: bool = False, dev: bool = False, setup: bool = True
) -> tuple[float, bool]:
    from image2image.main import setup_logger

    if IS_MAC:
        import os

        os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

    if info:
        from image2image.utils.system import get_system_info

        print("Collecting information. This might take a moment...")
        print(get_system_info(as_html=False))
        return sys.exit(0)

    if dev and IS_PYINSTALLER:
        click.echo("Developer mode is disabled in bundled app.")
        dev = False

    if verbosity is None:
        verbosity = 1
    verbosity = 0.5 if dev else 5 - int(verbosity)  # default is WARNING
    verbosity = max(0, verbosity)
    level = max(0.5, verbosity) * 10

    setup_logger(level=int(level), no_color=no_color, setup=setup)
    return level, dev


@click.group(
    context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 120, "ignore_unknown_options": True},
    invoke_without_command=True,
    cls=LazyGroupedGroup,
)
@click.option(
    "-t",
    "--tool",
    type=click.Choice(AVAILABLE_TOOLS),
    default="launcher",
    show_default=True,
)
@click.option(
    "-p",
    "--project_dir",
    help="Path to an Elastix/Valis project directory or config file, or a Fiducials project file"
    " (for 'elastix', 'valis', 'fiducials', 'validate', 'serial', or 'annotate' tool).",
    type=click.Path(exists=True, resolve_path=True, file_okay=True, dir_okay=True),
    show_default=True,
)
@click.option(
    "-f",
    "--file",
    help="Path to microscopy images (for 'viewer', 'illumination', or 'stains' tool).",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    callback=cli_parse_paths_sort,
)
@click.option(
    "-F",
    "--file_dir",
    help="Path to directory with microscopy images (for 'viewer', 'illumination', or 'stains' tool).",
    type=click.Path(exists=True, resolve_path=True, file_okay=False, dir_okay=True),
    show_default=True,
)
@click.version_option(__version__, prog_name="image2image")
@dev_options
@click.option(
    "--no_color",
    help="Flag to enable colored logs.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option("-q", "--quiet", "verbosity", flag_value=0, help="Minimal output")
@click.option("--debug", "verbosity", flag_value=45, help="Maximum output")
@click.option(
    "-v",
    "--verbose",
    "verbosity",
    default=1,
    count=True,
    help="Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print `DEBUG`"
    " information.",
)
@click.option("--info", is_flag=True, help="Print program information and exit.")
@click.pass_context
def cli(
    ctx: click.Context,
    tool: str,
    verbosity: float,
    no_color: bool,
    info: bool = False,
    dev: bool = False,
    project_dir: str | None = None,
    file: str | list[str] | None = None,
    file_dir: str | None = None,
    extras: ty.Any = None,
) -> None:
    """Launch image2image app.

    \b
    Available tools:
    launcher - opens a dialog where you can launch any of the tools.
    annotate - edits tissue classes, polygons and label objects with reviewed AI predictions
    viewer - opens a dialog where you can view images, shapes and points data
    fiducials (aliases: registration, register) - manually align images using fiducial markers
    warp - detect and edit landmarks, then align images with linear and nonlinear (TPS, B-spline) models
    crop - opens a dialog where you can crop (and mask) images
    elastix - opens a dialog where you can co-register whole slide images using i2reg-elastix
    valis - opens a dialog where you can co-register whole-slide images using i2reg-valis
    runner - opens a dialog where you can queue Elastix/Valis registration projects
    validate - compares registrations using independent landmarks, masks and deformation maps
    serial - prepares, registers and reconstructs serial sections as OME-Zarr volumes
    convert - opens a dialog where you can convert images to OME-TIFF
    volume - assembles aligned slides and selected channels into an OME-Zarr volume
    illumination - previews and exports dark, flat-field, and background correction
    stains - separates brightfield stains and normalizes batches against a reference slide
    merge - opens a dialog where you can merge multiple image channels and images together
    fusion - opens a dialog where you can prepare data for image fusion
    """
    level, dev = _cli_setup(verbosity, no_color, info, dev, setup=ctx.invoked_subcommand is None)
    if ctx.invoked_subcommand is None:
        from image2image.main import run

        run(
            level=int(level),
            no_color=no_color,
            dev=dev,
            tool=tool,
            image_path=file,
            image_dir=file_dir,
            project_dir=project_dir,
        )
    return


from image2image.serial_cli import serial

cli.add_command(serial, help_group="Registration")


@click.command("self-test", hidden=True)
@click.option(
    "--record",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help="Write the modules that import in this environment to a JSON file and exit.",
)
def selftest(record: str | None) -> None:
    """Check that this installation is complete: imports and image registration."""
    from image2image.utils.selftest import record_modules, run_self_test

    if record:
        click.echo(f"Recorded {len(record_modules(record))} importable modules to {record}")
        return
    sys.exit(0 if run_self_test(click.echo) else 1)


cli.add_command(selftest, help_group="Utility")

merge = None
if is_installed("image2image_io"):
    from image2image_io.cli import (  # type: ignore[assignment]
        combine,
        convert,
        crop,
        czi2tiff,
        cziinfo,
        czimerge,
        mask,
        merge,
        thumbnail,
        transform,
    )

    cli.add_command(convert, help_group="OME")
    cli.add_command(combine, help_group="OME")
    cli.add_command(crop, help_group="OME")
    cli.add_command(mask, help_group="OME")
    cli.add_command(cziinfo, help_group="CZI")
    cli.add_command(czi2tiff, help_group="CZI")
    cli.add_command(czimerge, help_group="CZI")
    cli.add_command(transform, help_group="Utility")
    cli.add_command(thumbnail, help_group="Utility")


if is_installed("image2image_reg"):
    # importing image2image_reg.cli takes seconds (dask, pandas, zarr, ...), and every GUI tool is started through
    # this module, so these commands are only imported when invoked or listed in the help
    cli.add_lazy_command("elastix", "image2image_reg.cli:elastix", help_group="Registration")
    cli.add_lazy_command("valis", "image2image_reg.cli:valis", help_group="Registration")
    cli.add_lazy_command("merge", "image2image_reg.cli:merge", help_group="Utility")
elif merge:
    cli.add_command(merge, help_group="Utility")


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 120,
        "ignore_unknown_options": True,
    },
    invoke_without_command=True,
    cls=GroupedGroup,
)
@click.option(
    "-f",
    "--file",
    help="Path to microscopy images (for 'viewer' tool).",
    type=click.UNPROCESSED,
    show_default=True,
    multiple=True,
    callback=cli_parse_paths_sort,
)
@click.option(
    "-F",
    "--file_dir",
    help="Path to directory with microscopy images (for 'viewer' tool).",
    type=click.Path(exists=True, resolve_path=True, file_okay=False, dir_okay=True),
    show_default=True,
)
@click.option(
    "--no_color",
    help="Flag to enable colored logs.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option("-q", "--quiet", "verbosity", flag_value=0, help="Minimal output")
@click.option("--debug", "verbosity", flag_value=45, help="Maximum output")
@click.option(
    "-v",
    "--verbose",
    "verbosity",
    default=1,
    count=True,
    help="Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print `DEBUG`"
    " information.",
)
def cli_viewer(
    verbosity: float, no_color: bool, file: str | list[str] | None = None, file_dir: str | None = None
) -> None:
    """Launch image2image Viewer app."""
    from image2image.main import run

    level = _cli_setup(verbosity, no_color)
    run(level=int(level), no_color=no_color, tool="viewer", image_path=file, image_dir=file_dir)


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 120,
        "ignore_unknown_options": True,
    },
    invoke_without_command=True,
    cls=GroupedGroup,
)
@click.option(
    "-p",
    "--project_dir",
    help="Path to an Elastix project directory or config file.",
    type=click.Path(exists=True, resolve_path=True, file_okay=True, dir_okay=True),
    show_default=True,
)
@click.option(
    "--no_color",
    help="Flag to enable colored logs.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option("-q", "--quiet", "verbosity", flag_value=0, help="Minimal output")
@click.option("--debug", "verbosity", flag_value=45, help="Maximum output")
@click.option(
    "-v",
    "--verbose",
    "verbosity",
    default=1,
    count=True,
    help="Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print `DEBUG`"
    " information.",
)
def cli_elastix(
    verbosity: float,
    no_color: bool,
    project_dir: str | None = None,
) -> None:
    """Launch image2image Viewer app."""
    from image2image.main import run

    level = _cli_setup(verbosity, no_color)
    run(level=int(level), no_color=no_color, tool="elastix", project_dir=project_dir)


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 120,
        "ignore_unknown_options": True,
    },
    invoke_without_command=True,
    cls=GroupedGroup,
)
@click.option(
    "-p",
    "--project_dir",
    help="Path to an Elastix/Valis registration project directory.",
    type=click.Path(exists=True, resolve_path=True, file_okay=False, dir_okay=True),
    show_default=True,
)
@click.option(
    "--no_color",
    help="Flag to enable colored logs.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option("-q", "--quiet", "verbosity", flag_value=0, help="Minimal output")
@click.option("--debug", "verbosity", flag_value=45, help="Maximum output")
@click.option(
    "-v",
    "--verbose",
    "verbosity",
    default=1,
    count=True,
    help="Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print `DEBUG`"
    " information.",
)
def cli_runner(
    verbosity: float,
    no_color: bool,
    project_dir: str | None = None,
) -> None:
    """Launch image2image Elastix/Valis Runner app."""
    from image2image.main import run

    level = _cli_setup(verbosity, no_color)
    run(level=int(level), no_color=no_color, tool="runner", project_dir=project_dir)


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 120,
        "ignore_unknown_options": True,
    },
    invoke_without_command=True,
    cls=GroupedGroup,
)
@click.option(
    "--no_color",
    help="Flag to enable colored logs.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option("-q", "--quiet", "verbosity", flag_value=0, help="Minimal output")
@click.option("--debug", "verbosity", flag_value=45, help="Maximum output")
@click.option(
    "-v",
    "--verbose",
    "verbosity",
    default=1,
    count=True,
    help="Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print `DEBUG`"
    " information.",
)
def cli_crop(verbosity: float, no_color: bool) -> None:
    """Launch image2image Viewer app."""
    from image2image.main import run

    level = _cli_setup(verbosity, no_color)
    run(level=int(level), no_color=no_color, tool="crop")


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 120,
        "ignore_unknown_options": True,
    },
    invoke_without_command=True,
    cls=GroupedGroup,
)
@click.option(
    "--no_color",
    help="Flag to enable colored logs.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option("-q", "--quiet", "verbosity", flag_value=0, help="Minimal output")
@click.option("--debug", "verbosity", flag_value=45, help="Maximum output")
@click.option(
    "-v",
    "--verbose",
    "verbosity",
    default=1,
    count=True,
    help="Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print `DEBUG`"
    " information.",
)
def cli_convert(verbosity: float, no_color: bool) -> None:
    """Launch image2image Viewer app."""
    from image2image.main import run

    level = _cli_setup(verbosity, no_color)
    run(level=int(level), no_color=no_color, tool="convert")


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 120,
        "ignore_unknown_options": True,
    },
    invoke_without_command=True,
    cls=GroupedGroup,
)
@click.option(
    "--no_color",
    help="Flag to enable colored logs.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option("-q", "--quiet", "verbosity", flag_value=0, help="Minimal output")
@click.option("--debug", "verbosity", flag_value=45, help="Maximum output")
@click.option(
    "-v",
    "--verbose",
    "verbosity",
    default=1,
    count=True,
    help="Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print `DEBUG`"
    " information.",
)
def cli_register(verbosity: float, no_color: bool) -> None:
    """Launch the Fiducials App."""
    from image2image.main import run

    level = _cli_setup(verbosity, no_color)
    run(level=int(level), no_color=no_color, tool="register")


def main() -> None:
    """Execute the "i2i" command line program."""
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli.main(windows_expand_args=False)  # type: ignore[attr-defined]


def main_viewer() -> None:
    """Execute the "i2i" command line program."""
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli_viewer.main(windows_expand_args=False)  # type: ignore[attr-defined]


def main_elastix() -> None:
    """Execute the "i2i" command line program."""
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli_elastix.main(windows_expand_args=False)  # type: ignore[attr-defined]


def main_runner() -> None:
    """Execute the "i2runner" command line program."""
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli_runner.main(windows_expand_args=False)  # type: ignore[attr-defined]


def main_register() -> None:
    """Execute the "i2i" command line program."""
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli_register.main(windows_expand_args=False)  # type: ignore[attr-defined]


def main_convert() -> None:
    """Execute the "i2i" command line program."""
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli_convert.main(windows_expand_args=False)  # type: ignore[attr-defined]


def main_crop() -> None:
    """Execute the "i2i" command line program."""
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli_crop.main(windows_expand_args=False)  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
