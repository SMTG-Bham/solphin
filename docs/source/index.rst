Home
========

.. raw:: html

   <img class="theme-light-only" src="_static/solphin_transparent.png" alt="solphin logo">
   <img class="theme-dark-only" src="_static/solphin_white.png" style="display:none;" alt="solphin logo">

``solphin`` helps characterise candidate photovoltaic materials from
first-principles calculations. It combines detailed-balance analysis with
the photovoltaic figure of merit of A. Crovetto, the Spectroscopic Limited
Maximum Efficiency (SLME), the Blank *et al.* maximum efficiency and
optical absorption plots to build a full picture of a material's
theoretical photovoltaic performance.

From an initial crystal structure, ``solphin`` generates the ``VASP`` or
``CASTEP`` input files for each required calculation, and reads the results
of either code.

.. raw:: html

   <img class="theme-light-only" src="_static/solphin_workflow_light.png"
        alt="Flowchart of the solphin workflow, from crystal structure through
        VASP or CASTEP calculations to the efficiency analysis">

   <img class="theme-dark-only" src="_static/solphin_workflow_dark.png"
        alt="Flowchart of the solphin workflow, from crystal structure through
        VASP or CASTEP calculations to the efficiency analysis"
        style="display:none;">

Citation
--------

If you use ``solphin`` in your work, please cite the following:

* Cox, P. U.; Russell, P. P.; Crovetto, A.; Squires, A. G.; Slocombe, L.; Scanlon, D. O. Solphin: Photovoltaic efficiency analysis for bulk materials using Python. 2026; https://arxiv.org/abs/2610.10028.
* Crovetto, A., 2024. A phenomenological figure of merit for photovoltaic
  materials. Journal of Physics: Energy, 6 (2), p.025009.
* Alex M. Ganose, Adam J. Jackson, David O. Scanlon. sumo: Command-line tools
  for plotting and analysis of periodic ab initio calculations. Journal of Open
  Source Software, 2018 3 (28), 717, doi:10.21105/joss.00717.

.. toctree::
   :maxdepth: 1

   installation
   tutorials
   api
   formalism
   publications
