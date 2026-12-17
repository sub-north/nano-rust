# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mount directories at places of a tree for one command, on a machine without a sandbox program.

A program of its own, started by its path and not imported (check_sandbox.launched)::

    python -I -S lent_mounts.py <mounts> <command> [<argument> ...]

``<mounts>`` is a JSON list of ``[source, place, writable]``, in the order to mount them. The
process leaves the user namespace and the mount namespace it was started in for new ones of its
own, in which the account's user and group are what they were (no other is mapped, and none is
root), makes every mount private to itself, binds each ``source`` at its ``place`` (for reading
unless ``writable``), and then becomes the command: the same process, the same environment, the
same working directory. The command is not confined: it sees the machine as the account does,
with those directories standing where they were asked for. The mounts are gone with the
command's last process and were never there for any other.

What the command sees otherwise than without the namespace: a file of another owner shows the
overflow user and group (65534) as its owner, and the account's other groups show as that group,
though they give the access they gave; a program that changes its user by its file's mode (sudo)
does not work; a file's group cannot be changed to one of those other groups; and nothing can be
made at the top of a directory that is mounted for reading, as under bubblewrap.

This is what bubblewrap does for a check with ``--dev-bind / /`` and ``--ro-bind`` (check_sandbox).
It needs the kernel to let an account make a user namespace, and no program beside Python: a
compute node that has no bubblewrap in its system directories has the kernel all the same. Where
the kernel refuses, this ends with status FAILED and one line on its standard error, before the
command was started (check_sandbox asks once, and lends by copying on such a machine).

Only the standard library, and no module of nanolize: the interpreter that runs this is started
isolated from the command's own environment.
"""
import ctypes
import json
import os
import re
import sys

FAILED = 125  # the exit status where the mounts could not be made: the command was not started
SAID = "nanolize: the directories lent to this check could not be mounted"  # how the line begins that says so
CLONE_NEWNS, CLONE_NEWUSER = 0x00020000, 0x10000000
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC, MS_REMOUNT, MS_BIND, MS_REC, MS_PRIVATE = 1, 2, 4, 8, 32, 4096, 16384, 1 << 18
# What a mount that is made read-only keeps of the file system it shows (statvfs's flag -> mount's): the
# kernel refuses a remount that drops one of them.
_KEPT = ((2, MS_NOSUID), (4, MS_NODEV), (8, MS_NOEXEC), (1024, 1024), (2048, 2048), (4096, 1 << 21))


def mounted(mounts):
    """Make the namespaces and the ``mounts`` (``[source, place, writable]``) for this process; OSError
    where the kernel refuses one of the steps."""
    libc = ctypes.CDLL(None, use_errno=True)

    def done(result, what):
        if result != 0:
            number = ctypes.get_errno()
            raise OSError(number, what + ": " + os.strerror(number))

    def mount(source, place, flags):
        done(libc.mount(None if source is None else os.fsencode(source), os.fsencode(place), None,
                        ctypes.c_ulong(flags), None), "mount at " + place)
    user, group = os.getuid(), os.getgid()
    done(libc.unshare(CLONE_NEWUSER | CLONE_NEWNS), "a user namespace with a mount namespace")
    if os.path.exists("/proc/self/setgroups"):
        with open("/proc/self/setgroups", "w") as stream:
            stream.write("deny")
    for name, number in (("uid_map", user), ("gid_map", group)):
        with open("/proc/self/" + name, "w") as stream:
            stream.write("%d %d 1" % (number, number))
    mount(None, "/", MS_REC | MS_PRIVATE)
    for source, place, writable in mounts:
        mount(source, place, MS_BIND | MS_REC)
        # For reading: the mount itself, and every mount that came with it below (a file system mounted
        # inside the directory would stay writable under a mount that is read-only at its top alone).
        for point in () if writable else _below(place):
            held = os.statvfs(point).f_flag
            mount(None, point, MS_BIND | MS_REMOUNT | MS_RDONLY | sum(flag for bit, flag in _KEPT if held & bit))


def _below(place):
    """The mount points at ``place`` and below it in this process's namespace, the outer ones first;
    ``place`` alone where the kernel's list cannot be read."""
    top = os.path.realpath(place)
    found = {top}
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as stream:
            for line in stream:
                fields = line.split(" ")
                if len(fields) > 4:
                    point = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), fields[4])
                    if point.startswith(top.rstrip("/") + "/"):
                        found.add(point)
    except OSError:
        pass
    return sorted(found, key=len)


def main(arguments):
    try:
        mounts, command = json.loads(arguments[0]), arguments[1:]
        if not command or not all(isinstance(item, list) and len(item) == 3 for item in mounts):
            raise ValueError("no command, or mounts that are not [source, place, writable]")
        mounted(mounts)
    except (OSError, ValueError, IndexError) as error:
        sys.stderr.write(SAID + " (" + str(error) + ")\n")
        return FAILED
    try:
        os.execvp(command[0], command)
    except OSError as error:
        sys.stderr.write("nanolize: " + command[0] + ": " + os.strerror(error.errno) + "\n")
        return 127 if error.errno == 2 else 126


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
