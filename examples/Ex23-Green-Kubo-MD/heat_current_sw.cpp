// LAMMPS plugin: compute ID group heat/current/sw file.sw
//
// Energy current J*V of a crystal of one element with the Stillinger-Weber potential, exact for its many-body forces:
//
//     J*V = sum_i e_i v_i + sum over pairs and triplets c of sum_{k in c} (x_k - x_c) (F_k^c . v_k)
//
// e_i is the kinetic energy and the share of the potential energy of atom i, as in compute pe/atom (halves of a pair, thirds of
// a triplet), F_k^c the force of c on its atom k, and x_c the mean position of the atoms of c. This is the time derivative of
// sum_i e_i x_i. compute heat/flux with stress/atom has the mean velocity of the triplet in place of v_k.
//
// Global vector of length 3 [energy*velocity], eV*angstrom/ps in metal units

#include "atom.h"
#include "comm.h"
#include "compute.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include <cmath>
#include <cstring>
#include <mpi.h>
#include <vector>

using namespace LAMMPS_NS;

namespace {

class ComputeHeatCurrentSW : public Compute {
 public:
  ComputeHeatCurrentSW(LAMMPS *lmp, int narg, char **arg) : Compute(lmp, narg, arg)
  {
    if (narg != 4) error->all(FLERR, "Usage: compute ID group heat/current/sw file.sw");
    vector_flag = 1;
    size_vector = 3;
    extvector = 1;
    comm_forward = 3;
    vector = new double[3];
    read_file(arg[3]);
  }

  ~ComputeHeatCurrentSW() override { delete[] vector; }

  void init() override { neighbor->add_request(this, FULL | OCCASIONAL); }
  void init_list(int, NeighList *ptr) override { list = ptr; }

  void compute_vector() override
  {
    invoked_vector = update->ntimestep;
    neighbor->build_one(list);
    comm->forward_comm(this);    // The velocities of the ghost atoms are otherwise those of half a step before
    double **x = atom->x, **v = atom->v;
    const int *mask = atom->mask;
    double sum[3] = {0.0, 0.0, 0.0};
    std::vector<int> near;
    std::vector<double> d;    // Vector to the neighbour, and its length

    for (int ii = 0; ii < list->inum; ii++) {
      const int i = list->ilist[ii];
      if (!(mask[i] & groupbit)) continue;
      const double mass = atom->rmass ? atom->rmass[i] : atom->mass[atom->type[i]];
      const double kinetic = 0.5 * force->mvv2e * mass * dot(v[i], v[i]);
      for (int a = 0; a < 3; a++) sum[a] += kinetic * v[i][a];

      near.clear();
      d.clear();
      for (int jj = 0; jj < list->numneigh[i]; jj++) {
        const int j = list->firstneigh[i][jj] & NEIGHMASK;
        const double r[3] = {x[j][0] - x[i][0], x[j][1] - x[i][1], x[j][2] - x[i][2]};
        const double square = dot(r, r);
        if (square >= cut * cut) continue;
        near.push_back(j);
        d.insert(d.end(), {r[0], r[1], r[2], std::sqrt(square)});
      }

      for (size_t j = 0; j < near.size(); j++) {
        const double *rj = &d[4 * j], *vj = v[near[j]];
        const double lj = rj[3], tail_j = 1.0 / (lj - cut);

        // The pair, seen from i: half of what the pair gives
        const double bp = B * std::pow(sigma / lj, p), bq = std::pow(sigma / lj, q);
        const double decay = A * epsilon * std::exp(sigma * tail_j);
        const double energy = decay * (bp - bq);
        const double slope = -decay * (p * bp - q * bq) / lj - energy * sigma * tail_j * tail_j;    // d energy / d r
        const double power = -slope / lj * 0.5 * (dot(rj, v[i]) + dot(rj, vj));    // of the force on j, for the mean velocity
        for (int a = 0; a < 3; a++) sum[a] += 0.5 * (0.5 * energy * (v[i][a] + vj[a]) + rj[a] * power);

        for (size_t k = j + 1; k < near.size(); k++) {
          const double *rk = &d[4 * k], *vk = v[near[k]];
          const double lk = rk[3], tail_k = 1.0 / (lk - cut);
          const double cosine = dot(rj, rk) / (lj * lk), delta = cosine - cosine0;
          const double both = lambda * epsilon * std::exp(gamma * sigma * (tail_j + tail_k));
          const double third = both * delta * delta, bend = 2.0 * both * delta;
          double fj[3], fk[3], fi[3];
          for (int a = 0; a < 3; a++) {
            const double uj = rj[a] / lj, uk = rk[a] / lk;
            fj[a] = third * gamma * sigma * tail_j * tail_j * uj - bend * (uk - cosine * uj) / lj;
            fk[a] = third * gamma * sigma * tail_k * tail_k * uk - bend * (uj - cosine * uk) / lk;
            fi[a] = -fj[a] - fk[a];
          }
          const double wi = dot(fi, v[i]), wj = dot(fj, vj), wk = dot(fk, vk), w = (wi + wj + wk) / 3.0;
          for (int a = 0; a < 3; a++)
            sum[a] += third / 3.0 * (v[i][a] + vj[a] + vk[a]) + rj[a] * (wj - w) + rk[a] * (wk - w);
        }
      }
    }
    MPI_Allreduce(sum, vector, 3, MPI_DOUBLE, MPI_SUM, world);
  }

  int pack_forward_comm(int n, int *which, double *buffer, int, int *) override
  {
    for (int m = 0; m < n; m++)
      for (int a = 0; a < 3; a++) buffer[3 * m + a] = atom->v[which[m]][a];
    return 3 * n;
  }

  void unpack_forward_comm(int n, int first, double *buffer) override
  {
    for (int m = 0; m < n; m++)
      for (int a = 0; a < 3; a++) atom->v[first + m][a] = buffer[3 * m + a];
  }

 private:
  // NeighConst::REQ_FULL and REQ_OCCASIONAL of neighbor.h
  static constexpr int FULL = NeighConst::REQ_FULL, OCCASIONAL = NeighConst::REQ_OCCASIONAL;
  NeighList *list = nullptr;
  double epsilon, sigma, cut, lambda, gamma, cosine0, A, B, p, q;

  static double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  void read_file(const char *name)
  {
    double value[11];
    int found = 0;
    if (comm->me == 0) {
      FILE *file = fopen(name, "r");
      if (!file) error->one(FLERR, "Cannot open Stillinger-Weber file {}", name);
      char line[1024];
      while (fgets(line, sizeof(line), file)) {
        if (char *comment = strchr(line, '#')) *comment = '\0';
        char e[3][64];
        const int n = sscanf(line, "%63s %63s %63s %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", e[0], e[1], e[2], &value[0],
                             &value[1], &value[2], &value[3], &value[4], &value[5], &value[6], &value[7], &value[8],
                             &value[9], &value[10]);
        if (n >= 13) found++;
      }
      fclose(file);
    }
    MPI_Bcast(&found, 1, MPI_INT, 0, world);
    if (found != 1) error->all(FLERR, "{} must have one line with 14 values, for one element", name);
    MPI_Bcast(value, 11, MPI_DOUBLE, 0, world);
    epsilon = value[0], sigma = value[1], cut = value[2] * value[1], lambda = value[3], gamma = value[4];
    cosine0 = value[5], A = value[6], B = value[7], p = value[8], q = value[9];
  }
};

Compute *create(LAMMPS *lmp, int narg, char **arg)
{
  return new ComputeHeatCurrentSW(lmp, narg, arg);
}

}    // namespace

// The interface of the PLUGIN package, from its lammpsplugin.h
extern "C" {
typedef Compute *(create_compute)(LAMMPS *, int, char **);
struct plugin_t {
  const char *version, *style, *name, *info, *author;
  create_compute *creator;
  void *handle;
};

void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  plugin_t plugin = {static_cast<LAMMPS *>(lmp)->version, "compute", "heat/current/sw",
                     "Energy current of Stillinger-Weber crystals", "InterfacePhononsToolkit", &create, handle};
  reinterpret_cast<void (*)(plugin_t *, void *)>(regfunc)(&plugin, lmp);
}
}
