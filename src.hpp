#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();
    
    size_t num_keys = i + 1;
    
    gpu_sim.MoveMatrixToSharedMem(current_query);
    for (size_t j = 0; j < num_keys; ++j) {
      gpu_sim.MoveMatrixToSharedMem(keys[j]);
      gpu_sim.MoveMatrixToSharedMem(values[j]);
    }
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    Matrix *K = matrix_memory_allocator.Allocate("K");
    gpu_sim.Copy(keys[0], K, kInSharedMemory);
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    for (size_t j = 1; j < num_keys; ++j) {
      Matrix *new_K = matrix_memory_allocator.Allocate("K_" + std::to_string(j));
      gpu_sim.Concat(K, keys[j], new_K, 0, kInSharedMemory);
      gpu_sim.Run(false, &matrix_memory_allocator);
      K = new_K;
    }
    
    Matrix *V = matrix_memory_allocator.Allocate("V");
    gpu_sim.Copy(values[0], V, kInSharedMemory);
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    for (size_t j = 1; j < num_keys; ++j) {
      Matrix *new_V = matrix_memory_allocator.Allocate("V_" + std::to_string(j));
      gpu_sim.Concat(V, values[j], new_V, 0, kInSharedMemory);
      gpu_sim.Run(false, &matrix_memory_allocator);
      V = new_V;
    }
    
    Matrix *K_T = matrix_memory_allocator.Allocate("K_T");
    gpu_sim.Copy(K, K_T, kInSharedMemory);
    gpu_sim.Run(false, &matrix_memory_allocator);
    gpu_sim.Transpose(K_T, kInSharedMemory);
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    Matrix *QK = matrix_memory_allocator.Allocate("QK");
    gpu_sim.MatMul(current_query, K_T, QK);
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    Matrix *softmax_result = nullptr;
    for (size_t row = 0; row < num_keys; ++row) {
      Matrix *row_mat = matrix_memory_allocator.Allocate("row_" + std::to_string(row));
      gpu_sim.GetRow(QK, row, row_mat, kInSharedMemory);
      gpu_sim.Run(false, &matrix_memory_allocator);
      
      Matrix *exp_row = matrix_memory_allocator.Allocate("exp_row_" + std::to_string(row));
      gpu_sim.MatExp(row_mat, exp_row);
      gpu_sim.Run(false, &matrix_memory_allocator);
      
      Matrix *sum_val = matrix_memory_allocator.Allocate("sum_" + std::to_string(row));
      gpu_sim.Sum(exp_row, sum_val);
      gpu_sim.Run(false, &matrix_memory_allocator);
      
      Matrix *softmax_row = matrix_memory_allocator.Allocate("sm_row_" + std::to_string(row));
      gpu_sim.MatDiv(exp_row, sum_val, softmax_row);
      gpu_sim.Run(false, &matrix_memory_allocator);
      
      if (softmax_result == nullptr) {
        softmax_result = softmax_row;
      } else {
        Matrix *new_sm = matrix_memory_allocator.Allocate("sm_" + std::to_string(row));
        gpu_sim.Concat(softmax_result, softmax_row, new_sm, 0, kInSharedMemory);
        gpu_sim.Run(false, &matrix_memory_allocator);
        softmax_result = new_sm;
      }
    }
    
    Matrix *result = matrix_memory_allocator.Allocate("result");
    gpu_sim.MatMul(softmax_result, V, result);
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    gpu_sim.MoveMatrixToGpuHbm(result);
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    rater.CommitAnswer(*result);
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
