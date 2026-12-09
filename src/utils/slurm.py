
import os, subprocess, signal, shutil, json, threading
from time import sleep
from contextlib import nullcontext
from ._small_functions_ import partial, compose
from .resource import resource_tid
from .data import save, load
from ._multiprocessing_.util import ForkAwareLock
from .tqdm import tqdm

ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
CACHE_PATH = os.path.join(ROOT_PATH, 'slurm_cache')
TEMP_PATH = os.path.join(ROOT_PATH, 'temp')

ANACONDA = 'anaconda3/2022.10/gcc-11.2.0'

SCRIPT = """#!/bin/bash

#SBATCH --job-name=computation
#SBATCH --output=%x.o%j
#SBATCH --error=%x.o%j
#SBATCH --time={time}
#SBATCH --mem={mem}
#SBATCH --nodes=1
#SBATCH --cpus-per-task={ncpu}
#SBATCH --partition={partition}
{array_bool}#SBATCH --array={array}

rm $SLURM_JOB_NAME.o$SLURM_JOB_ID
cd "{root_path}"

stdout="{stdout_path}"
exec >> "$stdout" 2>> "$stdout"

echo "job_id:$SLURM_JOB_ID, task_id:$SLURM_ARRAY_TASK_ID"
{env}
python -u <<EOF
from src.utils.data import save, load
save(0, {done_count!r})
save(load({input_path!r})(), {output_path!r})
EOF

python -u <<EOF
from src.utils.data import save, load
save(load({done_count!r}) + 1, {done_count!r})
EOF

touch "{done_path}"

"""

class FileArg:
    def __init__(self, path, **kwargs):
        self._path = path
        self._kwargs = kwargs
    def __reduce_ex__(self, protocol=None):
        return partial(load, self._path, **self._kwargs), ()

class EvalArg:
    def __init__(self, exp, **kwargs):
        self._exp = exp
        self._kwargs = kwargs
    def __reduce_ex__(self, protocol=None):
        return eval, (self._exp, self._kwargs)

def ssh_tail_follow(src, dst, *, cancel=None):
    if ':' in src:
        if ':' in dst:
            raise ValueError
        ssh, src = src.split(':')
        p = subprocess.Popen(['ssh', ssh, "while [ ! -f %s ]; do sleep 0.3; done" % src])
        if cancel is None:
            p.wait()
        else:
            while not cancel.is_set():
                try:
                    p.wait(0.3)
                    break
                except subprocess.TimeoutExpired:
                    pass
            else:
                p.kill()
                sleep(0.3)
                p.kill()
                return
        p = subprocess.Popen(
            ['ssh', ssh, "tail -f %s" % src],
            universal_newlines=True, stdout=open(dst, 'w', newline='\n')
        )
        if cancel is None:
            return p.wait()
        while not cancel.is_set():
            sleep(0.3)
        p.kill()
        sleep(0.3)
        p.kill()
        return
    else:
        raise NotImplementedError

def ssh_tqdm(src, total, *, cancel=None, verbose=1, callback=None):
    if ':' in src:
        ssh, src = src.split(':')
        with tqdm(total=total) as _t_:
            while True:
                try:
                    i = int(subprocess.run("ssh %s 'cat %s || echo 0'" % (ssh, src), check=True, shell=True, capture_output=True).stdout)
                except ValueError:
                    pass
                else:
                    _t_.set(i)
                if callback is not None:
                    subprocess.run(callback, check=True, shell=True, capture_output=True)
                if i == total or (cancel is not None and cancel.is_set()):
                    break
                sleep(5.)
    else:
        raise NotImplementedError

def scp(src, dst, *, dir=False, verbose=0, cancel=None):
    if ':' in src:
        if ':' in dst:
            raise ValueError
        ssh, src = src.split(':')
        p = subprocess.Popen(['ssh', ssh, "while [ ! -f %s ]; do sleep 0.3; done" % src])
        if cancel is None:
            p.wait()
        else:
            while not cancel.is_set():
                try:
                    p.wait(0.3)
                    break
                except subprocess.TimeoutExpired:
                    pass
            else:
                p.kill()
                sleep(0.3)
                p.kill()
                return 
        p = subprocess.Popen(['scp', *(['-r'] * bool(dir)), ':'.join([ssh, src]), dst])
        if cancel is None:
            return p.wait()
        while not cancel.is_set():
            try:
                p.wait(0.3)
                break
            except subprocess.TimeoutExpired:
                pass
        else:
            p.kill()
            sleep(0.3)
            p.kill()
            return
    else:
        raise NotImplementedError

def clear_cache(ssh=None):
    if ssh is not None:
        ssh, ssh_root = ssh.split(':')
        ssh_cache = os.path.join(ssh_root, 'slurm_cache')
        dirs = [ssh + ':' + ssh_cache, TEMP_PATH]
    else:
        dirs = [CACHE_PATH]
    while True:
        match input("remove cache at directories %r ?" % (dirs,)).lower():
            case 'y' | 'yes':
                if ssh is not None:
                    subprocess.run(r'ssh %s "rm -r \"%s\"/*"' % (ssh, ssh_cache), check=True, shell=True)
                    subprocess.run('rm -r "%s"/*' % TEMP_PATH, check=True, shell=True)
                else:
                    subprocess.run('rm -r "%s"/*' % CACHE_PATH, check=True, shell=True)
                return
            case 'n' | 'no':
                return
            case _:
                pass

def sbatch(
    fun, /, args=(), kwds={}, *, ncpu=1, mem='4gb', time='00:10:00', partition='cpu_short', array=None, env=None, ssh=None,
    output_path=None, remote_output_path=None, ext=None, stdout=None, verbose=1, cancel=None, clear=True
):
    if ext is not None and output_path is not None:
        raise ValueError
    if ssh is None and remote_output_path is not None:
        raise ValueError
    if output_path is not None:
        ext = output_path.rsplit('.', 1)[1]
    ext = ext or 'pkl'
    if array is not None:
        array = '1-%d' % array
    if ssh is not None:
        ssh, ssh_root = ssh.split(':')
        ssh_cache = os.path.join(ssh_root, 'slurm_cache')
        subprocess.run('ssh %s [ -d %s ] || mkdir %s' % (ssh, ssh_cache, ssh_cache), check=True, shell=True)
        ssh_workdir = os.path.join(ssh_cache, '_'.join(map(str, resource_tid())))
        workdir = os.path.join(TEMP_PATH, '_'.join(map(str, resource_tid())))
        if cancel is None:
            cancel = threading.Event()
    else:
        if not os.path.isdir(CACHE_PATH):
            os.mkdir(CACHE_PATH)
        workdir = os.path.join(CACHE_PATH, '_'.join(map(str, resource_tid())))
    if ssh is not None and env is None:
        env = True
    if env is True:
        env = '$ENV'
    if env is not None:
        env = '\nmodule purge\nmodule load %s\nsource activate %s\n' % (ANACONDA, env)
    if output_path is None:
        output_path = os.path.join(workdir, 'output.' + ext)
    if remote_output_path is None:
        remote_output_path = os.path.join(ssh_workdir, 'output.' + ext)
    format_dict = dict(
        ncpu=ncpu, mem=mem, time=time, partition=partition, env=env or '', 
        array=array, array_bool=('' if array else '#'),
        root_path=ROOT_PATH if ssh is None else ssh_root,
        stdout_path=(stdout_path := os.path.join(workdir if ssh is None else ssh_workdir, 'out.log')),
        input_path=(input_path := os.path.join(workdir if ssh is None else ssh_workdir, 'input.pkl')),
        output_path=(output_path_ := output_path if ssh is None else remote_output_path),
        done_path=(done_path := os.path.join(workdir if ssh is None else ssh_workdir, 'done.bool')),
        done_count=(done_count := os.path.join(workdir if ssh is None else ssh_workdir, 'done.json'))
    )
    script_path = os.path.join(workdir if ssh is None else ssh_workdir, 'script.sh')
    jobid_path = os.path.join(workdir if ssh is None else ssh_workdir, 'jobid.json')
    os.mkdir(workdir)
    if ssh is not None:
        subprocess.run('ssh %s mkdir %s' % (ssh, ssh_workdir), check=True, shell=True)
        temp_stdout_path = os.path.join(workdir, 'out.log')
        temp_input_path = os.path.join(workdir, 'input.pkl')
        temp_output_path = output_path
        temp_done_path = os.path.join(workdir, 'done.bool')
        temp_done_count = os.path.join(workdir, 'done.json')
        temp_script_path = os.path.join(workdir, 'script.sh')
        temp_jobid_path = os.path.join(workdir, 'jobid.json')
        if isinstance(fun, (tuple, list)):
            fun = compose(*fun)
        save(partial(fun, *args, **kwds) if len(args) or len(kwds) else fun, temp_input_path)
        del fun, args, kwds
        with open(temp_script_path, 'w') as file:
            file.write(SCRIPT.format(**format_dict))
        subprocess.run('scp %s %s:%s' % (temp_input_path, ssh, input_path), check=True, shell=True)
        subprocess.run('scp %s %s:%s' % (temp_script_path, ssh, script_path), check=True, shell=True)
        subprocess.run("ssh %s '[[ \"$(sbatch %s)\" =~ [^0-9]*([0-9]*) ]] && echo -n ${BASH_REMATCH[1]} > %s'" % (ssh, script_path, jobid_path), check=True, shell=True)
    else:
        save(partial(fun, *args, **kwds) if len(args) or len(kwds) else fun, input_path)
        del fun, args, kwds
        with open(script_path, 'w') as file:
            file.write(SCRIPT.format(**format_dict))
        subprocess.run('[[ "$(sbatch "%s")" =~ [^0-9]*([0-9]*) ]] && echo -n "${BASH_REMATCH[1]}" > "%s"' % (script_path, jobid_path), check=True, shell=True)
    try:
        if array is None:
            if verbose:
                display_lines = partial(print, end='', flush=True) if stdout is None else stdout.append_stdout
                if ssh is not None:
                    threading.Thread(target=ssh_tail_follow, args=(':'.join([ssh, stdout_path]), temp_stdout_path), kwargs=dict(cancel=cancel)).start()
                while not os.path.isfile(stdout_path if ssh is None else temp_stdout_path):
                    sleep(0.3)
                    if cancel is not None and cancel.is_set():
                        return
                f = open(stdout_path if ssh is None else temp_stdout_path, 'r', newline='\n')
                if lines := f.read():
                    display_lines(lines)
            if ssh is not None:
                threading.Thread(target=scp, args=(':'.join([ssh, done_path]), temp_done_path), kwargs=dict(cancel=cancel)).start()
            while not os.path.isfile(done_path if ssh is None else temp_done_path):
                if cancel is not None and cancel.is_set():
                    return
                if verbose and (lines := f.read()):
                    display_lines(lines)
                sleep(0.3)
            if ssh is not None:
                subprocess.run('scp %s:%s %s' % (ssh, output_path_, temp_output_path), check=True, shell=True)
            return load(output_path)
        else:
            ssh_tqdm(
                ':'.join([ssh, done_count]), total=int(array.split('-')[1]), cancel=cancel, verbose=verbose, 
                callback='scp %s:%s %s || true' % (ssh, ':'.join([ssh, stdout_path]), temp_stdout_path)
            )
    finally:
        if cancel is not None:
            cancel.set()
        if ssh is not None:
            subprocess.run("ssh %s 'scancel $(cat %s)'" % (ssh, jobid_path), check=True, shell=True)
        else:
            subprocess.run(['scancel', str(load(jobid_path))], check=True)
        if clear:
            if ssh is not None:
                subprocess.run('ssh %s "rm %s/*; rmdir %s"' % (ssh, ssh_workdir, ssh_workdir), check=True, shell=True)
            shutil.rmtree(workdir)

class async_sbatch(threading.Thread):
    def __init__(
        self, fun, /, args=(), kwds={}, *, ncpu=1, mem='4gb', time='00:10:00', partition='cpu_short', array=None, env=None, ssh=None,
        output_path=None, ext=None, verbose=1, stdout=None, clear=True
    ):
        super().__init__()
        self._cancel = threading.Event()
        self._stdout = stdout
        self._args = (fun, args, kwds)
        self._kwargs = dict(
            ncpu=ncpu, mem=mem, time=time, partition=partition, array=array, ssh=ssh, env=env, output_path=output_path, ext=ext, 
            stdout=self._stdout, cancel=self._cancel, verbose=verbose, clear=clear
        )
        self.start()
    def run(self):
        args, kwargs = self._args, self._kwargs
        del self._args, self._kwargs
        self._result = sbatch(*args, **kwargs)
    def stop(self):
        self._cancel.set()
    wait=threading.Thread.join
    def get(self, timeout=None):
        self.join(timeout)
        return self._result
    def __enter__(self):
        self.start()
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
