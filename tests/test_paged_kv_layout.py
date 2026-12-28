import unittest

from long_agent.npu_qwen import paged_rows, paged_sample, paged_shape, write_paged


class PagedKVLayout(unittest.TestCase):
    def test_probe_slots_match_bnnbsd_including_head_and_token_order(self):
        import torch
        g = torch.Generator().manual_seed(20261228)
        k, v = (torch.randn((33, 8, 128),generator=g).to(torch.bfloat16) for _ in range(2))
        slots = [*range(3*16,4*16),16,*range(4*16,5*16)]
        rows = paged_rows(slots,torch,'cpu')
        self.assertEqual(len(rows.unique()),33*8)
        caches = [torch.full(paged_shape(5),-128,dtype=torch.bfloat16) for _ in range(2)]
        for x,cache in zip((k,v),caches):
            self.assertEqual(tuple(cache.shape),(5,8,16,128))
            ptr = cache.data_ptr()
            write_paged(cache,rows,x)
            self.assertEqual(cache.data_ptr(),ptr)
            torch.testing.assert_close(cache[3].transpose(0,1),x[:16],rtol=0,atol=0)
            torch.testing.assert_close(cache[1,:,0,:],x[16],rtol=0,atol=0)
            torch.testing.assert_close(cache[4].transpose(0,1),x[17:],rtol=0,atol=0)
            self.assertTrue(bool((cache[1,:,1:,:]==-128).all()))
            self.assertTrue(bool((cache[0]==-128).all()))

    def test_remapped_pages_keep_all_layer_samples_and_decode_can_append(self):
        import torch
        g = torch.Generator().manual_seed(80)
        src = torch.randn((48,*paged_shape(5)),generator=g).to(torch.bfloat16)
        dst = torch.zeros_like(src)
        a,b = [3,1],[4,2]
        dst.index_copy_(1,torch.tensor(b),src.index_select(1,torch.tensor(a)))
        for page,mp,offset in ((3,4,0),(1,2,0)):
            from_src, from_dst = paged_sample(src,page,offset),paged_sample(dst,mp,offset)
            self.assertEqual(tuple(from_src.shape),(48,8,128))
            torch.testing.assert_close(from_src,from_dst,rtol=0,atol=0)
        append = torch.randn((1,8,128),generator=g).to(torch.bfloat16)
        rows = paged_rows([2*16+1],torch,'cpu')
        write_paged(dst[11],rows,append)
        torch.testing.assert_close(paged_sample(dst,2,1)[11],append[0],rtol=0,atol=0)
        torch.testing.assert_close(paged_sample(src,1,0),paged_sample(dst,2,0),rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
