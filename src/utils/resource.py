
import os
from time import time_ns

for env_var in ('SLURM_CPUS_PER_TASK', 'SLURM_CPUS_PER_NODE', 'NCPUS'):
    try:
        ncpu = int(os.environ[env_var])
    except:
        pass
    else:
        break
else:
    from multiprocessing import cpu_count
    ncpu = cpu_count()

# process_id = os.getpid()

for env_var in ('SLURM_JOB_ID', 'PBS_JOBID'):
    try:
        job_id = str(os.environ[env_var])
    except:
        pass
    else:
        if job_id:
            break
else:
    job_id = ''

for env_var in ('HOSTNAME', 'NAME'):
    try:
        hostname = str(os.environ[env_var])
    except:
        pass
    else:
        if hostname:
            break
else:
    hostname = ''

for env_var in ('USER', 'LOGNAME'):
    try:
        user = str(os.environ[env_var])
    except:
        pass
    else:
        if user:
            break
else:
    user = ''

def resource_hash():
    return os.getpid() + hash(hostname + job_id + user)

def resource_time_hash():
    return time_ns() + os.getpid() + hash(hostname + job_id + user)

def resource_id():
    return (os.getpid(), *filter(bool, (hostname, job_id,)))

def resource_tid():
    return (time_ns(), os.getpid(), *filter(bool, (hostname, job_id,)))
