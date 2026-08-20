# CHAMP Login and Job Execution Procedure

**Document Version:** 1.0  
**Last Updated:** August 2025  
**Audience:** Researchers and analysts with CHAMP cluster access  
**Purpose:** Step-by-step guide for logging in to the CHAMP HPC environment, setting up a project, submitting a PBS batch job, and retrieving results.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Establish SSH Access](#2-establish-ssh-access)
3. [Navigate to the Scratch Directory](#3-navigate-to-the-scratch-directory)
4. [Transfer the Project Repository](#4-transfer-the-project-repository)
5. [Load Required Software Modules](#5-load-required-software-modules)
6. [Create and Activate a Virtual Environment](#6-create-and-activate-a-virtual-environment)
7. [Edit the PBS Script](#7-edit-the-pbs-script)
8. [Submit the PBS Job](#8-submit-the-pbs-job)
9. [Monitor the Job](#9-monitor-the-job)
10. [Verify and Archive Outputs](#10-verify-and-archive-outputs)
11. [Transfer Output Files to the Local System](#11-transfer-output-files-to-the-local-system)
12. [View NetCDF Output Files](#12-view-netcdf-output-files)
13. [Appendix](#13-appendix)

---

## 1. Prerequisites

| Item | Description |
|---|---|
| **CHAMP Access Credentials** | Username and password provided by the system administrator. |
| **Gateway Credentials** | Username and password for the gateway server. |
| **SSH Client** | A terminal with SSH support (Linux/macOS native terminal; Windows PowerShell or PuTTY). |
| **SCP Utility** | Available on the local machine for file transfers. |
| **Git** | For cloning the project repository onto CHAMP. |

---

## 2. Establish SSH Access

### 2.1 Log in to the Gateway Server

Open a terminal and connect to the gateway server using either of the following methods:

**Option A — Gateway Login Script**

```bash
./gateway_login.sh
```

**Option B — Direct SSH**

```bash
ssh <username>@<gateway_ip>
```

Enter the password when prompted.

### 2.2 Log in to the CHAMP Server

From the gateway server, establish an X11-enabled SSH session to the CHAMP server:

```bash
ssh -X <username>@champ
```

Enter the password when prompted.

---

## 3. Navigate to the Scratch Directory

Once connected to the CHAMP login node, navigate to the scratch directory. This directory is intended for project repositories, large datasets, and computational workloads. The home directory (`/home/<username>`) has limited storage (~100 GB) and is intended primarily for personal configuration files.

```bash
cd /scratch/<username>
```

---

## 4. Transfer the Project Repository

The CHAMP login node cannot access the internet directly. An institute proxy must be configured before cloning external repositories.

### 4.1 Configure the Proxy

```bash
export http_proxy="http://14.139.134.20:3128"
export https_proxy="http://14.139.134.20:3128"
export ftp_proxy="ftp://14.139.134.20:3128"
export ftps_proxy="ftps://14.139.134.20:3128"
```

### 4.2 Load Git and Clone the Repository

```bash
module load git/2.33.1
git clone <GitHub_Repository_URL>
```

---

## 5. Load Required Software Modules

Before loading project modules, clear the environment to avoid conflicts:

```bash
module purge
module load python/3.11
```

> **Note:** This loads the Python interpreter into the current shell session. It does not persist across new sessions.

---

## 6. Create and Activate a Virtual Environment

Navigate into the project directory and set up an isolated Python environment:

```bash
cd <folder_name>
python3 -m venv venv
source venv/bin/activate
```

Install the required Python packages. If a `requirements.txt` file is present:

```bash
pip install -r requirements.txt
```

> **Note:** Only perform this step if the packages have not already been installed in an existing environment.

---

## 7. Edit the PBS Script

Navigate to the home directory and open the PBS script for editing:

```bash
cd ~
# or
cd /home/<username>
```

Open the script in a text editor (e.g., `nano`, `vim`):

```bash
nano champ_pbs_1node.bash
```

### 7.1 Set the Project Location

Replace the working directory line with the path to the project folder:

```bash
cd /home/<username>/<folder_name>
```

### 7.2 Load Modules and Activate the Environment

Update the module-loading and environment-activation lines as needed:

```bash
module load python/3.11
source ~/Cancer_Image_ML_Project/venv/bin/activate
```

### 7.3 Specify the Execution Command

Replace the final line with the Python script to execute, along with any required arguments:

```bash
time python3 cancer_image_prediction.py --epochs 15 --batch-size 32
```

### 7.4 Configure Job Resources

Adjust the following PBS directives based on the requirements of the project:

| Directive | Description | Example |
|---|---|---|
| `#PBS -l nodes=1` | Number of compute nodes | `nodes=1` |
| `#PBS -l ppn=8` | Number of CPU cores per node | `ppn=8` |
| `#PBS -l mpiprocs=8` | Number of MPI processes | `mpiprocs=8` |
| `#PBS -l walltime=02:00:00` | Maximum wall-clock time | `02:00:00` |

### 7.5 Set the Job Name

Update the job name to reflect the project or task:

```bash
#PBS -N Cancer_Image_ML_Job
```

A sample completed PBS script is shown below:

```bash
#!/bin/bash
#PBS -N Cancer_Image_ML_Job
#PBS -l nodes=1:ppn=8
#PBS -l mpiprocs=8
#PBS -l walltime=02:00:00
#PBS -q normal
#PBS -j oe

cd /home/<username>/Cancer_Image_ML_Project
module load python/3.11
source ~/Cancer_Image_ML_Project/venv/bin/activate
time python3 cancer_image_prediction.py --epochs 15 --batch-size 32
```

---

## 8. Submit the PBS Job

Submit the batch job from the directory containing the PBS script:

```bash
qsub champ_pbs_1node.bash
```

A successful submission returns a **Job ID**. For example:

```
468231.champ1
```

Record this Job ID for monitoring and troubleshooting.

---

## 9. Monitor the Job

Check the status of the submitted job using the Job ID:

```bash
qstat <job_id>
```

**Job states reference:**

| State | Meaning |
|---|---|
| `Q` | Queued — waiting for resources |
| `R` | Running — currently executing |
| `C` | Completed — job finished successfully |
| `H` | Held — job paused by the scheduler |
| `E` | Exiting — job is in the process of terminating |

---

## 10. Verify and Archive Outputs

After the job completes, perform the following verification steps:

1. Confirm that the expected output files have been generated in the project's output directory.
2. Review the PBS output log for any errors or warnings. The log is typically named `<job_name>.o<job_id>` or `<job_name>.log`.
3. Archive the outputs by creating a compressed zip file. **Ensure you are outside the project directory before zipping:**

```bash
cd ~
zip -r <output_archive_name>.zip <folder_name>/outputs/
```

**Example:**

```bash
zip -r Cancer_Image_ML_Project_output.zip Cancer_Image_ML_Project/outputs/
```

---

## 11. Transfer Output Files to the Local System

Output files must be transferred from CHAMP through the gateway server to the NEERI server, and finally to the local machine.

### 11.1 Copy from CHAMP to the Gateway Server

From the CHAMP server, execute:

```bash
scp /home/<username>/<filename> <username>@<gateway_server>:~
```

**Example:**

```bash
scp /home/<username>/Cancer_Image_ML_Project_output.zip <username>@<gateway_server>:~
```

Enter the gateway server password when prompted.

### 11.2 Copy from the Gateway Server to the NEERI Server

Log in to the NEERI server and execute:

```bash
scp <username>@<gateway_server>:~/<filename> <destination_directory>
```

**Examples:**

```bash
scp <username>@<gateway_server>:/home/<username>/Cancer_Image_ML_Project_output.zip /root/champ/
```

Or, if the current working directory is already the desired destination:

```bash
scp <username>@<gateway_server>:/home/<username>/Cancer_Image_ML_Project_output.zip .
```

Enter the gateway server password when prompted.

### 11.3 Copy from the NEERI Server to the Local Computer

On the local machine, execute:

```bash
scp <username>@<neeri_server>:<remote_file_path> <local_destination>
```

**Example (Windows PowerShell):**

```powershell
scp <username>@<neeri_server>:/root/champ/Cancer_Image_ML_Project_output.zip "C:\Users\<username>\Downloads\"
```

Enter the NEERI server password when prompted.

### 11.4 Verify the Download

Confirm that the file has been successfully copied to the destination by listing the directory contents:

```bash
ls -la <local_destination>
```

---

## 12. View NetCDF Output Files

The following tools can be used to inspect NetCDF (`.nc`) output files:

| Tool | Description | Link |
|---|---|---|
| **NASA Panoply** | A desktop application for visualizing climate and weather data | [Download](https://giss.nasa.gov/tools/panoply/) |
| **ncview** | A fast visual browser for NetCDF files | [Homepage](https://www.nccs.umd.edu/software/ncview) |
| **ncview (Documentation)** | Usage guide and tutorials | [Documentation](https://mcuntz.github.io/ncview/html/readme.html) |

---

## 13. Appendix

### 13.1 Useful Commands Quick Reference

| Action | Command |
|---|---|
| Connect to gateway | `ssh <username>@<gateway_ip>` |
| Connect to CHAMP | `ssh -X <username>@champ` |
| Navigate to scratch | `cd /scratch/<username>` |
| Configure proxy | `export http_proxy=http://14.139.134.20:3128` |
| Load Python | `module load python/3.11` |
| Purge modules | `module purge` |
| Submit job | `qsub <script_name>.bash` |
| Check job status | `qstat <job_id>` |
| Exit virtual environment | `deactivate` |

### 13.2 Support

For questions regarding cluster access, module availability, or job scheduling, contact the system administrator.
