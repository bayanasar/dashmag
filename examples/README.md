# Deployment examples

How a host gives a mag pool its machines. Each one is a recipe, not a part of the `mag-` crates:
the same library runs under every host. A recipe here says only what has run.

| recipe | host | what runs today |
|---|---|---|
| [`machine-list`](machine-list) | you: a list of machines written by hand, the program started by hand or over ssh | planning: a pool file for three machines and `mag plan` on it, with Rust or in Docker on CPU; three containers on CPU running three jobs, one machine taken back while they run; M-1's inference job, ResNet-18 in copies sharing public images, in a program of its own over `mag-mar` |
| [`slurm`](slurm) | one Slurm job per machine | in Docker on CPU, a controller and four nodes: two jobs placed against each other, a member's lease preempted while it runs a part and started again; and jobs that contend for the same devices |
