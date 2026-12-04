//! The warp and the normalisation after it allocate nothing: counted by a global allocator that
//! counts the allocations of the thread that asks it to, while it asks.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use dash_image::{Channels, GrayView, Homography, gray_to_nchw, warp_perspective};

struct Counting;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

fn note() {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations(f: impl FnOnce()) -> usize {
    COUNT.with(|c| c.set(0));
    COUNTING.with(|c| c.set(true));
    f();
    COUNTING.with(|c| c.set(false));
    COUNT.with(Cell::get)
}

#[test]
fn the_hot_path_allocates_nothing() {
    // The counter counts: a Vec is one allocation.
    assert_eq!(allocations(|| drop(std::hint::black_box(vec![1u8; 10]))), 1);

    let data: Vec<u8> = (0..640 * 480).map(|i| (i * 31 % 251) as u8).collect();
    let src = GrayView::new(&data, 640, 480, 640).unwrap();
    let perspective =
        Homography::new([0.9, -0.2, 14.0, 0.15, 1.1, -3.0, 0.0004, -0.0002, 1.0]).unwrap();
    let crop = Homography::crop(200.5, 120.25, 180.0, 180.0, 224, 224).unwrap();
    let mut pixels = vec![0u8; 224 * 224];
    let mut input = vec![0f32; 3 * 224 * 224];
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    for map in [perspective, crop] {
        let n = allocations(|| {
            warp_perspective(&src, &map, &mut pixels, 224, 224, 0).unwrap();
            gray_to_nchw(&pixels, Channels::GrayAsRgb, &mean, &std, &mut input).unwrap();
        });
        assert_eq!(n, 0, "{map:?}");
    }
}
